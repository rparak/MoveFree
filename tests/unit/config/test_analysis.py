"""Tests of the analysis config schema and of the shipped analysis config."""

from __future__ import annotations

from pathlib import Path

import pytest

from movefree.config import (
    CollisionConfig,
    ConfigError,
    InferenceTimingConfig,
    ModelAnalysisConfig,
    PathQualityConfig,
    from_dict,
    load_config,
)


def analysis(**changes: object) -> dict:
    return {
        "confidence_level": 0.9,
        "clearance_edges": [-0.02, 0.0],
    } | changes


def test_valid_analysis_config_is_loaded() -> None:
    config = from_dict(ModelAnalysisConfig, analysis())

    assert config.confidence_level == 0.9
    assert config.clearance_edges == (-0.02, 0.0)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"confidence_level": 1.0}, "confidence_level must lie in"),
        ({"confidence_level": 0.0}, "confidence_level must lie in"),
        ({"clearance_edges": []}, "at least one finite edge"),
        ({"clearance_edges": [0.0, -0.01]}, "must ascend"),
        ({"clearance_edges": [0.0, 0.0]}, "must ascend"),
    ],
)
def test_invalid_values_are_rejected(changes: dict, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        from_dict(ModelAnalysisConfig, analysis(**changes))


def test_shipped_analysis_config_fits_the_checker_of_the_evaluation(repo_root: Path) -> None:
    configs = repo_root / "configs"
    config = load_config(configs / "analysis" / "model.yaml", ModelAnalysisConfig)
    collision = load_config(configs / "collision" / "checker.yaml", CollisionConfig)

    # Wilson intervals at 95 % (docs/SPEC.md, "Evaluation protocol").
    assert config.confidence_level == 0.95
    # The bins end below the safety margin, and tell a penetration from a near miss.
    assert config.clearance_edges[-1] < collision.safety_margin
    assert 0.0 in config.clearance_edges
    assert config.clearance_edges[0] < 0.0


def test_shipped_inference_timing_measures_the_cpu_with_one_thread_and_the_gpu(
    repo_root: Path,
) -> None:
    config = load_config(
        repo_root / "configs" / "analysis" / "inference.yaml", InferenceTimingConfig
    )

    # MoveFree-IL inference on the CPU and on the GPU of the Mac (docs/SPEC.md,
    # "Evaluation protocol"); one thread on the CPU, as in every timed run of the learned planners.
    assert config.devices == ("cpu", "mps")
    assert config.cpu_threads == 1


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"devices": []}, "at least one device and none twice"),
        ({"devices": ["cpu", "cpu"]}, "at least one device and none twice"),
        ({"devices": ["tpu"]}, "expected one of"),
        ({"devices": ["mps", "cpu"]}, "the first device must be cpu"),
        ({"cpu_threads": 0}, "cpu_threads must be at least 1"),
        ({"warmup_scenes": 5}, "unknown key"),
    ],
)
def test_invalid_inference_timing_config_is_rejected(changes: dict, message: str) -> None:
    data = {"devices": ["cpu", "mps"], "cpu_threads": 1} | changes
    with pytest.raises(ConfigError, match=message):
        from_dict(InferenceTimingConfig, data)


def path_quality(**changes: object) -> dict:
    examples = {
        "table": "final_test",
        "model": "s0",
        "planner_seed": 0,
        "passages": ["left", "under"],
        "levels": [["rrt_connect", "il", "il_hybrid"], ["rrt_connect"]],
        "ood_table": "ood_size_yaw",
        "ood_stage": "repair",
    }
    data = {
        "report_run": "2026-12-11_1224_final_report",
        "sets": ["final_test", "ood_size_yaw"],
        "percentile": 95,
        "examples": examples,
    }
    example_changes = changes.pop("examples", {})
    return data | changes | {"examples": examples | example_changes}


def test_shipped_path_quality_config_compares_the_final_sets_of_the_final_report(
    repo_root: Path,
) -> None:
    path = repo_root / "configs" / "analysis" / "path_quality.yaml"
    config = load_config(path, PathQualityConfig)

    assert config.report_run == "2026-12-11_1224_final_report"
    assert config.sets == ("final_test", "ood_size_yaw", "ood_place")
    assert config.percentile == 95.0
    assert config.examples.passages == ("left", "right", "over", "under")
    assert config.examples.levels[0] == ("rrt_connect", "il", "il_hybrid")
    assert (config.examples.model, config.examples.planner_seed) == ("s0", 0)
    assert (config.examples.ood_table, config.examples.ood_stage) == ("ood_size_yaw", "repair")


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"report_run": "runs/2026-12-11_1224_final_report"}, "run folder name"),
        ({"report_run": ""}, "run folder name"),
        ({"sets": []}, "sets must name a table"),
        ({"sets": ["final_test", "final_test"]}, "sets must name a table"),
        ({"percentile": 50}, "percentile must lie in"),
        ({"percentile": 100}, "percentile must lie in"),
        ({"examples": {"table": "ood_place"}}, "example scenes come from the sets"),
        ({"examples": {"ood_table": "ood_place"}}, "example scenes come from the sets"),
        ({"examples": {"passages": []}}, "passages must name a class"),
        ({"examples": {"passages": ["left", "left"]}}, "passages must name a class"),
        ({"examples": {"levels": []}}, "at least one level"),
        ({"examples": {"levels": [[]]}}, "a level must name a method"),
        ({"examples": {"levels": [["il", "il"]]}}, "a level must name a method"),
        ({"examples": {"levels": [["prm"]]}}, "a level names methods among"),
        ({"examples": {"planner_seed": -1}}, "planner_seed must not be negative"),
        ({"examples": {"ood_stage": "sampling"}}, "ood_stage must be one of"),
    ],
)
def test_invalid_path_quality_config_is_rejected(changes: dict, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        from_dict(PathQualityConfig, path_quality(**changes))
