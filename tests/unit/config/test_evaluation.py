"""Tests of the evaluation config schema and of the shipped evaluation config."""

from __future__ import annotations

import copy
import dataclasses
from pathlib import Path

import pytest

from movefree.config import (
    ConfigError,
    DatasetConfig,
    EvaluationConfig,
    PlannerSetting,
    TrainedModel,
    display_name,
    from_dict,
    load_config,
)


def valid_evaluation() -> dict:
    return {
        "method": "rrt_connect",
        "robot": "robots/ur5e.yaml",
        "scenes": "scenes/train.yaml",
        "collision": "collision/checker.yaml",
        "planner": "planners/rrt_connect.yaml",
        "postprocessing": "planners/postprocessing.yaml",
        "first_scene_seed": 800,
        "scene_count": 200,
        "planner_seed": 0,
        "warmup_queries": 5,
        "goal_tolerance": 1e-9,
        "trajectory_check_time_step": 0.00037,
    }


def with_value(name: str, value: object) -> dict:
    data = copy.deepcopy(valid_evaluation())
    data[name] = value
    return data


def test_valid_evaluation_config_is_loaded() -> None:
    config = from_dict(EvaluationConfig, valid_evaluation())

    assert config.method == "rrt_connect"
    assert config.postprocessing == Path("planners/postprocessing.yaml")
    assert config.scene_seeds == range(800, 1000)
    assert (config.warmup_queries, config.goal_tolerance) == (5, 1e-9)


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("method", "prm", "expected one of 'rrt_connect', 'il', 'il_hybrid'"),
        ("trajectory_check_time_step", 0.0, "trajectory_check_time_step must be positive"),
        ("first_scene_seed", -1, "first_scene_seed and planner_seed must not be negative"),
        ("planner_seed", -1, "first_scene_seed and planner_seed must not be negative"),
        ("scene_count", 0, "scene_count must be at least 1"),
        ("warmup_queries", -1, "warmup_queries must not be negative"),
        ("goal_tolerance", -1e-9, "goal_tolerance must be finite and not negative"),
        ("scene_count", 200.0, "expected int, got float"),
        ("time_limit", 5.0, "unknown key"),
    ],
)
def test_invalid_evaluation_values_are_rejected(name: str, value: object, message: str) -> None:
    with pytest.raises(ConfigError) as error:
        from_dict(EvaluationConfig, with_value(name, value))

    assert message in str(error.value)


@pytest.mark.parametrize(
    ("name", "scenes", "first_scene_seed"),
    [
        ("ood_size_yaw_final", "scenes/ood.yaml", 130000),
        ("ood_place_final", "scenes/ood_place.yaml", 140000),
    ],
)
def test_final_ood_sets_differ_from_the_final_test_in_their_scenes_only(
    repo_root: Path, name: str, scenes: str, first_scene_seed: int
) -> None:
    configs = repo_root / "configs" / "evaluation"
    test = load_config(configs / "final_test.yaml", EvaluationConfig)

    config = load_config(configs / f"{name}.yaml", EvaluationConfig)

    assert test.scene_count == 1000
    assert config == dataclasses.replace(
        test,
        scenes=Path(scenes),
        first_scene_seed=first_scene_seed,
        settings=config.settings,
        models=config.models,
    )


def test_final_test_set_is_the_test_split_of_the_final_dataset(repo_root: Path) -> None:
    configs = repo_root / "configs"
    config = load_config(configs / "evaluation" / "final_test.yaml", EvaluationConfig)
    dataset = load_config(configs / "datasets" / "final.yaml", DatasetConfig)

    (test_split,) = (split for split in dataset.splits if split.name == "test")
    assert config.scene_seeds == test_split.scene_seeds
    assert config.scenes == dataset.scenes


def test_settings_and_models_are_named_once_and_found_by_their_name() -> None:
    data = valid_evaluation() | {
        "settings": [
            {
                "name": "rrt_connect",
                "method": "rrt_connect",
                "planner": "planners/rrt_connect.yaml",
            },
            {"name": "il_n16", "method": "il", "planner": "planners/il.yaml", "candidates": 16},
            {
                "name": "il_hybrid_n8_b0p2",
                "method": "il_hybrid",
                "planner": "planners/il_hybrid.yaml",
                "candidates": 8,
                "repair_budget": 0.2,
            },
        ],
        "models": [{"name": "s0", "training_run": "runs/a"}],
    }

    config = from_dict(EvaluationConfig, data)

    assert config.setting("il_n16") == PlannerSetting(
        "il_n16", "il", Path("planners/il.yaml"), candidates=16
    )
    assert config.setting("il_hybrid_n8_b0p2").repair_budget == 0.2
    assert config.setting("rrt_connect").candidates is None
    assert config.setting("rrt_connect").planner_seed is None
    assert config.model("s0") == TrainedModel("s0", Path("runs/a"))
    with pytest.raises(ValueError, match="no planner setting 'il_n8' .*it has rrt_connect, il_n16"):
        config.setting("il_n8")
    with pytest.raises(ValueError, match="no model 's1' in the evaluation config \\(it has s0\\)"):
        config.model("s1")
    # Without settings and models, as the configs of the benchmark of phase 3.
    plain = from_dict(EvaluationConfig, valid_evaluation())
    assert (plain.settings, plain.models) == ((), ())
    with pytest.raises(ValueError, match="it has none"):
        plain.model("s0")


@pytest.mark.parametrize(
    ("setting", "message"),
    [
        ({"name": "il-n8", "method": "il"}, "lowercase letters, digits and underscores"),
        ({"name": "prm", "method": "prm"}, "expected one of"),
        ({"name": "rrt", "method": "rrt_connect", "candidates": 8}, "only a learned method"),
        ({"name": "il", "method": "il", "candidates": 0}, "candidates must be at least 1"),
        ({"name": "il", "method": "il", "repair_budget": 0.1}, "only IL-Hybrid has a repair"),
        ({"name": "h", "method": "il_hybrid", "repair_budget": 0.0}, "must be positive"),
        ({"name": "r", "method": "rrt_connect", "planner_seed": -1}, "must not be negative"),
    ],
)
def test_invalid_setting_is_rejected(setting: dict, message: str) -> None:
    data = valid_evaluation() | {"settings": [{"planner": "planners/il.yaml"} | setting]}

    with pytest.raises(ConfigError, match=message):
        from_dict(EvaluationConfig, data)


def test_names_of_settings_and_models_are_unique_and_well_formed() -> None:
    twice = {"name": "il_n8", "method": "il", "planner": "planners/il.yaml"}
    with pytest.raises(ConfigError, match="every setting must have a name of its own"):
        from_dict(EvaluationConfig, valid_evaluation() | {"settings": [twice, twice]})
    model = {"name": "s0", "training_run": "runs/a"}
    with pytest.raises(ConfigError, match="every model must have a name of its own"):
        from_dict(EvaluationConfig, valid_evaluation() | {"models": [model, model]})
    with pytest.raises(ConfigError, match="lowercase letters"):
        from_dict(EvaluationConfig, valid_evaluation() | {"models": [model | {"name": "S0"}]})


def test_final_sets_name_the_settings_and_models_of_phase_5(repo_root: Path) -> None:
    configs = repo_root / "configs" / "evaluation"
    test = load_config(configs / "final_test.yaml", EvaluationConfig)

    def rrt(seed: int) -> PlannerSetting:
        planner = Path("planners/rrt_connect.yaml")
        return PlannerSetting(f"rrt_connect_p{seed}", "rrt_connect", planner, planner_seed=seed)

    def il(n: int) -> PlannerSetting:
        return PlannerSetting(f"il_n{n}", "il", Path("planners/il.yaml"), candidates=n)

    def hybrid(n: int) -> PlannerSetting:
        planner = Path("planners/il_hybrid.yaml")
        return PlannerSetting(
            f"il_hybrid_n{n}_b0p05", "il_hybrid", planner, candidates=n, repair_budget=0.05
        )

    # The final test (owner, docs/DECISIONS.md, 2026-12-08): RRT-Connect with three
    # planner seeds, the chosen setting of both learned methods, N = 1 for the MSE
    # baseline as a planner, and the ablation of N.
    assert list(test.settings) == [
        rrt(0),
        rrt(1),
        rrt(2),
        il(16),
        hybrid(16),
        il(1),
        il(8),
        il(32),
        il(64),
        hybrid(8),
        hybrid(32),
        hybrid(64),
    ]
    assert [(model.name, model.training_run) for model in test.models] == [
        ("s0", Path("runs/2026-12-06_1632_final_cvae_s0_base_s0")),
        ("s1", Path("runs/2026-12-06_1711_final_cvae_s1_base_s1")),
        ("s2", Path("runs/2026-12-06_1751_final_cvae_s2_base_s2")),
        ("mse_s0", Path("runs/2026-12-06_1830_final_mse_s0_base_s0")),
        ("mse_s1", Path("runs/2026-12-06_1906_final_mse_s1_base_s1")),
        ("mse_s2", Path("runs/2026-12-06_1941_final_mse_s2_base_s2")),
        # The ablation of the size of the dataset (owner, docs/DECISIONS.md, 2026-12-08).
        ("scenes5000_s0", Path("runs/2026-12-11_0343_final_cvae_scenes5000_s0_base_s0")),
        ("scenes5000_s1", Path("runs/2026-12-11_0416_final_cvae_scenes5000_s1_base_s1")),
        ("scenes5000_s2", Path("runs/2026-12-11_0449_final_cvae_scenes5000_s2_base_s2")),
        ("scenes10000_s0", Path("runs/2026-12-11_0612_final_cvae_scenes10000_s0_base_s0")),
        ("scenes10000_s1", Path("runs/2026-12-11_0648_final_cvae_scenes10000_s1_base_s1")),
        ("scenes10000_s2", Path("runs/2026-12-11_0723_final_cvae_scenes10000_s2_base_s2")),
    ]
    # The final OOD sets: RRT-Connect with planner seed 0 and the chosen settings.
    for name in ("ood_size_yaw_final", "ood_place_final"):
        ood = load_config(configs / f"{name}.yaml", EvaluationConfig)
        assert list(ood.settings) == [rrt(0), il(16), hybrid(16)]
        assert ood.models == test.models[:3]


def test_methods_have_their_names_for_readers() -> None:
    # The names of the owner (docs/DECISIONS.md, 2026-12-11); the keys stay in code.
    assert display_name("rrt_connect") == "RRT-Connect (baseline)"
    assert display_name("il", "mse") == "MoveFree-IL (MSE)"
    assert display_name("il", "cvae") == "MoveFree-IL (CVAE)"
    assert display_name("il_hybrid", "cvae") == "MoveFree-IL-Hybrid (CVAE)"


@pytest.mark.parametrize(
    ("method", "kind", "message"),
    [
        ("rrt", None, "method"),
        ("rrt_connect", "cvae", "has no model"),
        ("il", None, "model_kind"),
        ("il_hybrid", "gan", "model_kind"),
    ],
)
def test_a_name_needs_a_known_method_and_the_kind_of_its_model(
    method: str, kind: str | None, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        display_name(method, kind)
