"""Tests of the schema of the final report and of the shipped report config."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from movefree.config import (
    ConfigError,
    CriteriaConfig,
    FinalReportConfig,
    MethodRuns,
    RolesConfig,
    from_dict,
    load_config,
)

CRITERIA = {"c1_share": 0.99, "c2_speedup": 5.0, "c3_rate": 0.8, "confidence_level": 0.95}
ROLES = {
    "final_test": "evaluation/final_test.yaml",
    "rrt_connect": ["rrt_p0", "rrt_p1"],
    "il": "il_n16",
    "il_hybrid": "il_hybrid_n16",
    "models": ["s0", "s1"],
    "mse_models": ["mse_s0"],
    "c4_samples": 8,
    "coverage_samples": 16,
    "split": "test",
    "reproduction": "evaluation/final_reproduction.yaml",
    "reproduction_scenes": 50,
}
BASE = {"criteria": CRITERIA, "roles": ROLES}


def test_shipped_report_has_the_thresholds_of_the_project(repo_root: Path) -> None:
    config = load_config(repo_root / "configs" / "report" / "final.yaml", FinalReportConfig)

    # docs/SPEC.md, "Success criteria", and the Wilson intervals of the project.
    assert config.criteria == CriteriaConfig(**CRITERIA)
    # The roles (docs/decisions/0009-how-results-are-judged.md), and the settings and
    # models that the final evaluation config defines.
    roles = config.roles
    assert roles.rrt_connect == ("rrt_connect_p0", "rrt_connect_p1", "rrt_connect_p2")
    assert roles.models == ("s0", "s1", "s2")
    assert (roles.c4_samples, roles.coverage_samples, roles.split) == (8, 16, "test")
    assert roles.reproduction_scenes == 50
    evaluation = yaml.safe_load((repo_root / "configs" / roles.final_test).read_text())
    settings = {setting["name"]: setting for setting in evaluation["settings"]}
    for name in roles.rrt_connect:
        assert settings[name]["method"] == "rrt_connect"
    assert settings[roles.il]["method"] == "il" and settings[roles.il]["candidates"] == 16
    assert settings[roles.il_hybrid]["method"] == "il_hybrid"
    assert set(roles.models) <= {model["name"] for model in evaluation["models"]}
    trained = {model["name"]: model["training_run"] for model in evaluation["models"]}
    assert roles.mse_models == ("mse_s0", "mse_s1", "mse_s2")
    assert all("_cvae_" in trained[name] for name in roles.models)
    assert all("_mse_" in trained[name] for name in roles.mse_models)
    # The reproduction set: the first 50 scenes of the final test, with its judge,
    # the settings of the roles and the first model as on the final test.
    reproduction = yaml.safe_load((repo_root / "configs" / roles.reproduction).read_text())
    assert reproduction["scene_count"] == roles.reproduction_scenes
    for key in ("robot", "scenes", "first_scene_seed", "collision", "postprocessing"):
        assert reproduction[key] == evaluation[key], key
    for key in ("planner_seed", "warmup_queries", "goal_tolerance", "trajectory_check_time_step"):
        assert reproduction[key] == evaluation[key], key
    for setting in reproduction["settings"]:
        assert setting == settings[setting["name"]]
    assert {setting["name"] for setting in reproduction["settings"]} == {
        roles.rrt_connect[0],
        roles.il,
        roles.il_hybrid,
    }
    (model,) = reproduction["models"]
    assert model == {"name": roles.models[0], "training_run": trained[roles.models[0]]}
    # The runs named so far follow the roles: one per setting of RRT-Connect and one
    # per model of the learned methods, in their order, in the first runs and the repeat.
    for runs in (config.final_test, config.timing_repeat):
        for name, setting in zip(runs.rrt_connect, roles.rrt_connect, strict=True):
            assert name.endswith(f"_{setting}")
        for name, model in zip(runs.il_hybrid, roles.models, strict=True):
            assert name.endswith(f"_{roles.il_hybrid}_{model}")
    for name, model in zip(config.final_test.il, roles.models, strict=True):
        assert name.endswith(f"_{roles.il}_{model}")
    assert config.timing_repeat.il == ()


def test_report_names_runs_by_their_role() -> None:
    config = from_dict(
        FinalReportConfig,
        BASE
        | {
            "final_test": {"rrt_connect": ["a", "b"], "il_hybrid": ["c"]},
            "ood_sets": [
                {
                    "name": "ood_place",
                    "evaluation": "evaluation/ood_place_final.yaml",
                    "runs": {"il": ["d"]},
                }
            ],
            "reproduction": [{"method": "il", "first": "e", "repeat": "f"}],
            "ablations": [{"name": "n_ablation", "runs": ["g"]}],
        },
    )

    assert config.roles == RolesConfig(
        **(ROLES | {"rrt_connect": ("rrt_p0", "rrt_p1"), "models": ("s0", "s1")})
        | {
            "mse_models": ("mse_s0",),
            "final_test": Path("evaluation/final_test.yaml"),
            "reproduction": Path("evaluation/final_reproduction.yaml"),
        }
    )

    assert config.final_test == MethodRuns(rrt_connect=("a", "b"), il_hybrid=("c",))
    assert config.final_test.all() == ("a", "b", "c")
    assert config.timing_repeat == MethodRuns()
    assert config.ood_sets[0].runs.il == ("d",)
    assert (config.c4_cvae, config.coverage, config.inference) == ((), (), ())


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"criteria": CRITERIA | {"c1_share": 0.0}}, "c1_share must be in"),
        ({"criteria": CRITERIA | {"c3_rate": 1.5}}, "c3_rate must be in"),
        ({"criteria": CRITERIA | {"c2_speedup": 0.0}}, "c2_speedup must be positive"),
        ({"reproduction": [{"method": "prm", "first": "a", "repeat": "b"}]}, "expected one of"),
        (
            {"ood_sets": [{"name": "OOD place", "evaluation": "e.yaml", "runs": {}}]},
            "must be a name",
        ),
        ({"final_test": {"rrt": ["a"]}}, "unknown key"),
        ({"reproduction": [{"method": "il", "first": "a", "repeat": "a"}]}, "its own repeat"),
        (
            {
                "reproduction": [
                    {"method": "il", "first": "a", "repeat": "b"},
                    {"method": "il", "first": "c", "repeat": "d"},
                ]
            },
            "one reproduction pair per method",
        ),
        (
            {"final_test": {"il_hybrid": ["a"]}, "timing_repeat": {"rrt_connect": ["a"]}},
            "other runs than the first",
        ),
        ({"roles": ROLES | {"models": ["s0", "s0"]}}, "none twice"),
        ({"roles": ROLES | {"mse_models": ["s0"]}}, "both a CVAE and an MSE model"),
        ({"roles": ROLES | {"rrt_connect": []}}, "at least one"),
        ({"roles": ROLES | {"c4_samples": 0}}, "c4_samples must be at least 1"),
        ({"roles": ROLES | {"reproduction_scenes": 0}}, "reproduction_scenes must be at least"),
        ({"roles": {k: v for k, v in ROLES.items() if k != "split"}}, "split"),
    ],
)
def test_invalid_report_config_is_rejected(changes: dict, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        from_dict(FinalReportConfig, BASE | changes)
