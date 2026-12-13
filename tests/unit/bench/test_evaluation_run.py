"""Tests of movefree.bench.evaluation_run that plan nothing; runs are made in
tests/integration/test_evaluate.py and tests/unit/examples/."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest
import yaml

from movefree.bench import evaluation_run as module
from movefree.config import EvaluationConfig, PlannerSetting, load_config


@pytest.fixture
def evaluation(repo_root: Path) -> EvaluationConfig:
    return load_config(repo_root / "configs" / "examples" / "benchmark.yaml", EvaluationConfig)


@pytest.mark.parametrize(("load", "started"), [(2.0, True), (2.01, False)])
def test_run_starts_at_a_load_up_to_the_largest_one_allowed(
    evaluation: EvaluationConfig,
    repo_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    load: float,
    started: bool,
) -> None:
    monkeypatch.setattr(module, "load_average", lambda: {"1_min": load, "5_min": 0, "15_min": 0})
    run = {"runs_dir": tmp_path / "runs", "root": repo_root, "max_load": 2.0}

    # A setting the config does not have: a run that starts ends there.
    if started:
        with pytest.raises(ValueError, match="missing"):
            module.run_evaluation(evaluation, "loaded", setting="missing", **run)
    else:
        with pytest.raises(module.MachineLoadedError, match="load average 2.01 is above 2.00"):
            module.run_evaluation(evaluation, "loaded", setting="missing", **run)
    assert not (tmp_path / "runs").exists()


def test_a_learned_setting_of_a_config_with_models_needs_one(
    evaluation: EvaluationConfig,
) -> None:
    choice = module.chosen(evaluation, "il_hybrid", "cvae")
    assert (choice.setting.method, choice.model.name) == ("il_hybrid", "cvae")
    assert module.chosen(evaluation, "rrt_connect", None).model is None

    with pytest.raises(ValueError, match="il_hybrid needs one, given by --model"):
        module.chosen(evaluation, "il_hybrid", None)
    with pytest.raises(ValueError, match="not by rrt_connect"):
        module.chosen(evaluation, "rrt_connect", "cvae")


def test_run_stores_the_setting_it_measured_and_its_load_limit(
    evaluation: EvaluationConfig,
    repo_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(module, "load_average", lambda: {"1_min": 0.5, "5_min": 0, "15_min": 0})
    # A config whose own method and seed are others than those of the setting measured.
    setting = PlannerSetting(
        "rrt_connect_p3", "rrt_connect", Path("planners/rrt_connect.yaml"), planner_seed=3
    )
    config = dataclasses.replace(
        evaluation,
        method="il",
        planner=Path("planners/il.yaml"),
        scene_count=1,
        warmup_queries=0,
        models=(),
        settings=(setting,),
    )

    run = module.run_evaluation(
        config,
        "measured",
        runs_dir=tmp_path / "runs",
        root=repo_root,
        setting="rrt_connect_p3",
        max_load=4.0,
    )

    stored = yaml.safe_load((run.run_dir / "config.yaml").read_text(encoding="utf-8"))
    assert stored["script"] == "evaluate.py"
    assert (stored["method"], stored["setting"]) == ("rrt_connect", "rrt_connect_p3")
    assert stored["model"] is None
    assert stored["evaluation"]["planner_seed"] == 3
    assert stored["evaluation"]["method"] == "rrt_connect"
    assert stored["evaluation"]["planner"] == "planners/rrt_connect.yaml"
    assert stored["max_load"] == 4.0
    assert stored["torch_threads"] is None
    lines = (run.run_dir / "queries.jsonl").read_text(encoding="utf-8").splitlines()
    (query,) = [json.loads(line) for line in lines]
    # Planned with the method and the seed of the setting.
    assert (query["method"], query["planner_seed"]) == ("rrt_connect", 3)
    assert run.metrics["queries"]["count"] == 1
    assert run.metrics["load_average"]["start"]["1_min"] == 0.5
