"""Tests of movefree.setup, the shortest way to plan a query."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from movefree.config import ILHybridPlannerConfig, load_config
from movefree.planning import PlanStatus
from movefree.scenes import SceneGenerator
from movefree.setup import REPOSITORY_CONFIGS, load_setup

SCENE_SEED = 121006


def test_the_default_configs_are_those_of_the_repository(repo_root: Path) -> None:
    setup = load_setup()

    assert repo_root / "configs" == REPOSITORY_CONFIGS
    assert setup.configs_dir == repo_root / "configs"
    assert setup.root == repo_root
    assert setup.robot.name == "ur5e"
    assert setup.collision.safety_margin == 0.01


def test_configs_elsewhere_are_read_from_there_and_the_root_follows_them(
    repo_root: Path, tmp_path: Path
) -> None:
    configs = tmp_path / "configs"
    shutil.copytree(repo_root / "configs", configs)
    # One value changed in the copy of a config of each kind.
    for name, old, new in (
        ("collision/checker.yaml", "safety_margin: 0.01", "safety_margin: 0.02"),
        ("planners/rrt_connect.yaml", "time_limit: 5.0", "time_limit: 7.0"),
    ):
        file = configs / name
        text = file.read_text(encoding="utf-8")
        assert old in text
        file.write_text(text.replace(old, new), encoding="utf-8")

    setup = load_setup(configs)

    assert (setup.configs_dir, setup.root) == (configs, tmp_path)
    assert setup.collision.safety_margin == 0.02  # noqa: PLR2004 - the changed value
    assert setup.time_limit("rrt_connect") == 7.0  # noqa: PLR2004 - the changed value
    # The robot model is read below the root, where the copy has no third_party/.
    with pytest.raises(ValueError, match="third_party"):
        setup.random_scene(SCENE_SEED)
    with_root = load_setup(configs, root=repo_root)
    assert with_root.root == repo_root
    assert with_root.random_scene(SCENE_SEED) == load_setup().random_scene(SCENE_SEED)


def test_a_random_scene_is_that_of_the_scene_generator(repo_root: Path) -> None:
    setup = load_setup()

    scene = setup.random_scene(SCENE_SEED)

    expected = SceneGenerator(setup.robot, setup.scenes, setup.collision, repo_root).generate(
        SCENE_SEED
    )
    assert scene == expected


def test_rrt_connect_plans_a_query_within_its_time_limit() -> None:
    setup = load_setup()
    scene = setup.random_scene(SCENE_SEED)

    result = setup.planner("rrt_connect").plan(
        scene.q_start, scene.q_goal, scene, setup.time_limit("rrt_connect"), seed=0
    )

    assert result.status is PlanStatus.SUCCESS
    np.testing.assert_allclose(result.path[0], scene.q_start)
    np.testing.assert_allclose(result.path[-1], scene.q_goal)
    assert result.duration is not None


def test_a_learned_method_takes_its_model_from_its_config_or_from_a_run(
    repo_root: Path, tmp_path: Path
) -> None:
    setup = load_setup()
    shipped = load_config(repo_root / "configs/planners/il_hybrid.yaml", ILHybridPlannerConfig)

    assert setup.planner_config("il_hybrid") == shipped
    assert setup.time_limit("il_hybrid") == shipped.time_limit
    own = setup.planner_config("il_hybrid", training_run=tmp_path / "run")
    assert own.training_run == tmp_path / "run"
    assert own.candidates == shipped.candidates
    # The model is read when the planner is built.
    with pytest.raises(ValueError, match="run is not a finished run"):
        setup.planner("il_hybrid", training_run=tmp_path / "run")


@pytest.mark.parametrize(
    ("method", "options", "message"),
    [
        ("prm", {}, "method: expected one of rrt_connect, il, il_hybrid, got 'prm'"),
        ("rrt_connect", {"training_run": Path("runs/x")}, "rrt_connect uses no trained model"),
    ],
)
def test_a_method_or_model_that_does_not_fit_is_refused(
    method: str, options: dict, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        load_setup().planner(method, **options)
