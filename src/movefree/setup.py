"""The configs of a MoveFree checkout, loaded once: the shortest way to plan a query.

``load_setup`` reads the robot, the shared collision checker, the scene
generator and the post-processing from a ``configs/`` folder (by default the
one of the repository this package lives in), and builds the planner of each
method from its planner config::

    from movefree.setup import load_setup

    setup = load_setup()
    scene = setup.random_scene(seed=121006)
    planner = setup.planner("il_hybrid")
    result = planner.plan(scene.q_start, scene.q_goal, scene, setup.time_limit("il_hybrid"), seed=0)

It adds no behaviour of its own: the configs, the builders and ``plan`` are
those that the scripts and the benchmark use (``movefree.config``,
``movefree.planning.RRTConnectPlanner``, ``movefree.hybrid``).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path

from movefree.bench.evaluation import Planner
from movefree.config import (
    METHODS,
    CollisionConfig,
    ILHybridPlannerConfig,
    ILPlannerConfig,
    PostProcessingConfig,
    RobotConfig,
    RRTConnectPlannerConfig,
    SceneConfig,
    load_config,
)
from movefree.hybrid import load_il_hybrid_planner, load_il_planner
from movefree.planning import RRTConnectPlanner
from movefree.scenes import Scene, SceneGenerator

REPOSITORY_CONFIGS = Path(__file__).resolve().parents[2] / "configs"
"""The ``configs/`` folder of the repository that this package is installed from."""

PlannerConfig = RRTConnectPlannerConfig | ILPlannerConfig | ILHybridPlannerConfig
"""The planner config of a method."""

_PLANNER_CONFIGS: dict[str, tuple[str, type[PlannerConfig]]] = {
    "rrt_connect": ("planners/rrt_connect.yaml", RRTConnectPlannerConfig),
    "il": ("planners/il.yaml", ILPlannerConfig),
    "il_hybrid": ("planners/il_hybrid.yaml", ILHybridPlannerConfig),
}
_BUILDERS = {
    "rrt_connect": RRTConnectPlanner,
    "il": load_il_planner,
    "il_hybrid": load_il_hybrid_planner,
}
if set(_PLANNER_CONFIGS) != set(METHODS) or set(_BUILDERS) != set(METHODS):
    raise RuntimeError("movefree.setup builds other methods than movefree.config names")


@dataclass(frozen=True)
class Setup:
    """The configs of a checkout, and the scenes and planners made from them.

    Attributes:
        configs_dir: The ``configs/`` folder the configs were read from.
        root: Directory that the robot model and the training runs of the
            planner configs are relative to.
        robot: The robot.
        collision: The shared collision checker, with its safety margin.
        scenes: The scene generator's config: start, goal and one box on
            their direct motion.
        postprocessing: Spline and time parametrization, the same for every
            method.
    """

    configs_dir: Path
    root: Path
    robot: RobotConfig
    collision: CollisionConfig
    scenes: SceneConfig
    postprocessing: PostProcessingConfig

    def random_scene(self, seed: int) -> Scene:
        """A scene of the generator: a random start, goal and box on their direct motion.

        Args:
            seed: Scene seed; the same seed gives the same scene.

        Returns:
            The scene, with the seed.

        Raises:
            SceneGenerationError: If no valid scene is found for the seed.
        """
        return SceneGenerator(self.robot, self.scenes, self.collision, self.root).generate(seed)

    def planner_config(self, method: str, *, training_run: Path | None = None) -> PlannerConfig:
        """The planner config of a method, as ``configs/planners/<method>.yaml`` holds it.

        Args:
            method: ``rrt_connect``, ``il`` or ``il_hybrid``.
            training_run: For ``il`` and ``il_hybrid``, a training run in place
                of the released model that the config names; absolute or
                relative to ``root``.

        Returns:
            The typed planner config.

        Raises:
            ValueError: If the method is unknown, or a training run is given
                for RRT-Connect.
        """
        if method not in _PLANNER_CONFIGS:
            raise ValueError(f"method: expected one of {', '.join(METHODS)}, got {method!r}")
        name, schema = _PLANNER_CONFIGS[method]
        config = load_config(self.configs_dir / name, schema)
        if training_run is not None:
            if method == "rrt_connect":
                raise ValueError("rrt_connect uses no trained model")
            config = dataclasses.replace(config, training_run=Path(training_run))
        return config

    def time_limit(self, method: str) -> float:
        """The time limit of a query of a method [s], from its planner config."""
        return self.planner_config(method).time_limit

    def planner(self, method: str, *, training_run: Path | None = None) -> Planner:
        """Builds the planner of a method; a learned one loads its model here, once.

        Args:
            method: ``rrt_connect``, ``il`` or ``il_hybrid``.
            training_run: For ``il`` and ``il_hybrid``, a training run in place
                of the released model; absolute or relative to ``root``.

        Returns:
            The planner; ``planner.plan(q_start, q_goal, scene, time_limit,
            seed=...)`` plans a query.

        Raises:
            ValueError: If the method is unknown, a training run is given for
                RRT-Connect, its planner config cannot be read
                (``ConfigError``), or the trained model or the robot model
                cannot be read (``TrainedRunError``, ``CheckpointError``,
                ``RobotModelError``).
        """
        config = self.planner_config(method, training_run=training_run)
        return _BUILDERS[method](self.robot, self.collision, config, self.root, self.postprocessing)


def load_setup(configs_dir: Path | str | None = None, *, root: Path | str | None = None) -> Setup:
    """Loads the configs of a checkout.

    Args:
        configs_dir: The ``configs/`` folder; by default that of the repository
            this package is installed from, so the code need not run from the
            repository root.
        root: Directory that the robot model (``third_party/``) and the
            training runs (``runs/``) are relative to; by default the parent
            of ``configs_dir``.

    Returns:
        The setup.

    Raises:
        ConfigError: If a config cannot be read or does not match its schema
            (a ``ValueError``).
    """
    configs = REPOSITORY_CONFIGS if configs_dir is None else Path(configs_dir).resolve()
    return Setup(
        configs_dir=configs,
        root=configs.parent if root is None else Path(root).resolve(),
        robot=load_config(configs / "robots/ur5e.yaml", RobotConfig),
        collision=load_config(configs / "collision/checker.yaml", CollisionConfig),
        scenes=load_config(configs / "scenes/train.yaml", SceneConfig),
        postprocessing=load_config(configs / "planners/postprocessing.yaml", PostProcessingConfig),
    )
