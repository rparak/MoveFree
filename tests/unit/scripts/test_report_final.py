"""Tests of the rules of scripts/report_final.py on run folders written by hand.

The runs are what ``scripts/evaluate.py``, ``scripts/evaluate_model.py`` and
``scripts/measure_inference.py`` store, built from the settings and models of a
small evaluation config; ``tests/integration/test_report_final.py`` makes real runs.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml

from movefree.config import FinalReportConfig, from_dict

CRITERIA = {"c1_share": 0.99, "c2_speedup": 5.0, "c3_rate": 0.8, "confidence_level": 0.95}
JUDGE = ("robot", "scenes", "collision", "postprocessing")


@pytest.fixture(scope="module")
def script(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("report_final")


class Runs:
    """An evaluation config with two CVAE models and one MSE model, and runs of its settings."""

    def __init__(self, module: ModuleType, folder: Path) -> None:
        self.module = module
        self.runs_dir = folder / "runs"
        self.runs_dir.mkdir()
        trainings = folder / "trainings"
        models = []
        for name, kind in (("s0", "cvae"), ("s1", "cvae"), ("m0", "mse"), ("x0", "cvae")):
            training = trainings / f"train_{name}"
            training.mkdir(parents=True)
            stored = {"training": {"model": kind, "data": {"train_scene_fraction": 1.0}}}
            (training / "config.yaml").write_text(yaml.safe_dump(stored), encoding="utf-8")
            models.append({"name": name, "training_run": str(training)})
        evaluation = {
            "method": "rrt_connect",
            "robot": "robots/ur5e.yaml",
            "scenes": "scenes/train.yaml",
            "first_scene_seed": 900,
            "scene_count": 100,
            "collision": "collision/checker.yaml",
            "planner": "planners/rrt_connect.yaml",
            "postprocessing": "planners/postprocessing.yaml",
            "planner_seed": 0,
            "warmup_queries": 5,
            "goal_tolerance": 1e-9,
            "trajectory_check_time_step": 0.00037,
            "models": models,
            "settings": [
                *(
                    {
                        "name": f"rrt_p{seed}",
                        "method": "rrt_connect",
                        "planner": "planners/rrt_connect.yaml",
                        "planner_seed": seed,
                    }
                    for seed in (0, 1)
                ),
                {"name": "il_n4", "method": "il", "planner": "planners/il.yaml", "candidates": 4},
                {"name": "il_n8", "method": "il", "planner": "planners/il.yaml", "candidates": 8},
                {
                    "name": "hybrid",
                    "method": "il_hybrid",
                    "planner": "planners/il_hybrid.yaml",
                    "candidates": 4,
                    "repair_budget": 0.05,
                },
            ],
        }
        self.evaluation_file = folder / "evaluation.yaml"
        self.evaluation_file.write_text(yaml.safe_dump(evaluation), encoding="utf-8")
        self.expected = module.expected_set(self.evaluation_file)
        self.roles = {
            "final_test": str(self.evaluation_file),
            "rrt_connect": ["rrt_p0", "rrt_p1"],
            "il": "il_n4",
            "il_hybrid": "hybrid",
            "models": ["s0", "s1"],
            "mse_models": ["m0"],
            "c4_samples": 8,
            "coverage_samples": 16,
            "split": "test",
            "reproduction": str(self.evaluation_file),
            "reproduction_scenes": 100,
        }

    def write(self, name: str, config: dict[str, Any], metrics: dict[str, Any]) -> str:
        folder = self.runs_dir / name
        folder.mkdir()
        (folder / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
        (folder / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
        return name

    def evaluation_config(self, setting: str, model: str | None) -> dict[str, Any]:
        """The config that evaluate.py stores for a setting and a model of the config."""
        want = self.module.expected_run(self.expected, setting, model)
        raw = yaml.safe_load(self.evaluation_file.read_text(encoding="utf-8"))
        measured = raw | {
            "method": want["method"],
            "planner": want["planner_file"],
            "planner_seed": want["planner_seed"],
        }
        return {
            "script": "evaluate.py",
            "evaluation": measured,
            "setting": setting,
            "model": model,
            "method": want["method"],
            **{key: self.expected[key] for key in JUDGE},
            "planner": want["planner"],
        }

    def evaluate(
        self,
        name: str,
        setting: str,
        model: str | None = None,
        *,
        successes: int = 100,
        median: float = 0.01,
        change: Callable[[dict[str, Any]], None] | None = None,
    ) -> str:
        config = self.evaluation_config(setting, model)
        if change is not None:
            change(config)
        timing = {"median": median, "p95": median}
        metrics = {
            "queries": {
                "successes": successes,
                "count": 100,
                "no_scene": 0,
                "errors": 0,
                "over_time_limit": 0,
                "clock_cut": 0,
            },
            "planning_time_s": timing,
            "step_time_s": {},
            "trajectories": {"count": successes, "valid": successes, "slowed_down": 0},
        }
        return self.write(name, config, metrics)

    def judge(
        self,
        name: str,
        model: str,
        rates: tuple[float, float],
        *,
        kind: str = "cvae",
        samples: int = 8,
        split: str = "test",
        content_hash: str = "h",
        trained_on: str | None = None,
    ) -> str:
        config = {
            "script": "evaluate_model.py",
            "training_run": f"train_{model}",
            "training": {"model": kind},
            "dataset": {"name": "final", "content_hash": content_hash, "split": split},
            "model": {"trained_on": {"content_hash": trained_on or content_hash}},
            "samples": samples,
        }
        metrics = {
            "judged_scenes": {
                "per_sample_success": {"rate": rates[0]},
                "class_coverage": {"rate": rates[1]},
            }
        }
        return self.write(name, config, metrics)

    def report(self, roles: dict[str, Any] | None = None, **parts: object) -> FinalReportConfig:
        data = {"criteria": CRITERIA, "roles": self.roles | (roles or {}), **parts}
        return from_dict(FinalReportConfig, data)


@pytest.fixture
def runs(script: ModuleType, tmp_path: Path) -> Runs:
    return Runs(script, tmp_path)


def complete_final_test(runs: Runs, prefix: str = "") -> dict[str, list[str]]:
    """Runs of every role of the final test, named in another order than the roles."""
    return {
        "rrt_connect": [runs.evaluate(f"{prefix}rrt{seed}", f"rrt_p{seed}") for seed in (1, 0)],
        "il": [runs.evaluate(f"{prefix}il_{m}", "il_n4", m, successes=85) for m in ("s1", "s0")],
        "il_hybrid": [
            runs.evaluate(f"{prefix}hybrid_{m}", "hybrid", m, successes=99, median=0.002)
            for m in ("s1", "s0")
        ],
    }


def test_criteria_are_judged_when_all_of_their_runs_are_there(
    script: ModuleType, runs: Runs
) -> None:
    final = complete_final_test(runs)
    repeat = complete_final_test(runs, "again_")
    del repeat["il"]
    cvae = [runs.judge(f"c4_{m}", m, (0.5, 0.6)) for m in ("s1", "s0")]
    mse = [runs.judge("c4_m0", "m0", (0.2, 0.1), kind="mse")]
    report = runs.report(final_test=final, timing_repeat=repeat, c4_cvae=cvae, c4_mse=mse)

    verdicts, tables = script.criteria(report, runs.runs_dir)

    assert all(verdicts[name]["passed"] for name in ("C1", "C2", "C3", "C4"))
    # The runs in the order of the settings and models of the roles.
    assert [seed["run"] for seed in verdicts["C1"]["seeds"]] == ["hybrid_s0", "hybrid_s1"]
    assert [run["run"] for run in verdicts["C1"]["rrt_connect"]] == ["rrt0", "rrt1"]
    assert [seed["run"] for seed in verdicts["C3"]["seeds"]] == ["il_s0", "il_s1"]
    assert len(verdicts["C2"]["timings"]) == 2
    assert verdicts["C2"]["timings"][1]["seeds"][0]["run"] == "again_hybrid_s0"
    assert [run["run"] for run in verdicts["C4"]["class_coverage"]["cvae"]] == ["c4_s0", "c4_s1"]
    assert [row["run"] for row in tables["final_test"]] == [
        "rrt0",
        "rrt1",
        "il_s0",
        "il_s1",
        "hybrid_s0",
        "hybrid_s1",
    ]
    assert tables["final_test"][4]["candidates"] == 4
    assert tables["final_test"][4]["training_scene_fraction"] == 1.0


def test_a_criterion_without_all_of_its_runs_is_incomplete(script: ModuleType, runs: Runs) -> None:
    final = complete_final_test(runs)
    # One model of IL-Hybrid and one seed of RRT-Connect missing; pure IL complete.
    partial = final | {"il_hybrid": final["il_hybrid"][:1]}
    cvae = [runs.judge("c4_s0", "s0", (0.5, 0.6))]
    mse = [runs.judge("c4_m0", "m0", (0.2, 0.1), kind="mse")]
    report = runs.report(final_test=partial, c4_cvae=cvae, c4_mse=mse)

    verdicts, _ = script.criteria(report, runs.runs_dir)

    for name in ("C1", "C2", "C4"):
        assert verdicts[name]["incomplete"] and not verdicts[name]["passed"], name
    assert verdicts["C3"]["passed"] and "incomplete" not in verdicts["C3"]
    no_rrt = runs.report(final_test=final | {"rrt_connect": final["rrt_connect"][:1]})
    assert script.criteria(no_rrt, runs.runs_dir)[0]["C1"]["incomplete"]
    # C2 also needs all of the repeat.
    repeat = {"rrt_connect": [runs.evaluate("again_rrt0", "rrt_p0")]}
    with_repeat = runs.report(final_test=final, timing_repeat=repeat)
    verdicts, _ = script.criteria(with_repeat, runs.runs_dir)
    assert verdicts["C1"]["passed"] and verdicts["C2"]["incomplete"]


def test_a_repeat_whose_config_has_grown_still_times_c2(script: ModuleType, runs: Runs) -> None:
    final = complete_final_test(runs)

    def grown(config: dict[str, Any]) -> None:
        # A model of an ablation added to the evaluation config after the first runs.
        config["evaluation"]["models"].append({"name": "extra", "training_run": "runs/extra"})

    repeat = {
        "rrt_connect": [
            runs.evaluate(f"again_rrt{seed}", f"rrt_p{seed}", change=grown) for seed in (0, 1)
        ],
        "il_hybrid": [
            runs.evaluate(f"again_{m}", "hybrid", m, median=0.002, change=grown)
            for m in ("s0", "s1")
        ],
    }

    verdicts, _ = script.criteria(
        runs.report(final_test=final, timing_repeat=repeat), runs.runs_dir
    )

    assert verdicts["C2"]["passed"]
    with_il = repeat | {"il": [runs.evaluate("again_il", "il_n4", "s0")]}
    with pytest.raises(script.ReportError, match="holds no run of MoveFree-IL"):
        script.criteria(runs.report(final_test=final, timing_repeat=with_il), runs.runs_dir)


def other_model(config: dict[str, Any]) -> None:
    config["planner"]["training_run"] = config["planner"]["training_run"].replace("s0", "s1")


def other_seed(config: dict[str, Any]) -> None:
    config["evaluation"]["planner_seed"] = 7


def other_candidates(config: dict[str, Any]) -> None:
    config["planner"]["candidates"] = 32


def other_judge(config: dict[str, Any]) -> None:
    config["collision"]["safety_margin"] = 0.5


def other_scenes(config: dict[str, Any]) -> None:
    config["evaluation"]["first_scene_seed"] = 901


@pytest.mark.parametrize(
    ("method", "setting", "change", "message"),
    [
        ("il_hybrid", "hybrid", other_model, "did not measure the setting hybrid"),
        ("rrt_connect", "rrt_p0", other_seed, "did not measure the setting rrt_p0"),
        ("il", "il_n4", other_candidates, "did not measure the setting il_n4"),
        ("il_hybrid", "hybrid", other_judge, "with its judge"),
        ("rrt_connect", "rrt_p0", other_scenes, "with its judge"),
        ("il", "il_n8", None, "is of the setting il_n8"),
    ],
)
def test_a_run_that_did_not_measure_its_role_is_refused(
    script: ModuleType,
    runs: Runs,
    method: str,
    setting: str,
    change: Callable[[dict[str, Any]], None] | None,
    message: str,
) -> None:
    model = None if method == "rrt_connect" else "s0"
    name = runs.evaluate("run", setting, model, change=change)

    with pytest.raises(script.ReportError, match=message):
        script.criteria(runs.report(final_test={method: [name]}), runs.runs_dir)


def test_runs_of_a_model_outside_the_roles_or_twice_are_refused(
    script: ModuleType, runs: Runs
) -> None:
    outside = runs.evaluate("x0", "il_n4", "x0")
    twice = [runs.evaluate(f"il_{index}", "il_n4", "s0") for index in (0, 1)]

    with pytest.raises(script.ReportError, match="is of the model x0"):
        script.criteria(runs.report(final_test={"il": [outside]}), runs.runs_dir)
    with pytest.raises(script.ReportError, match="repeat a model"):
        script.criteria(runs.report(final_test={"il": twice}), runs.runs_dir)


@pytest.mark.parametrize(
    ("role", "arguments", "message"),
    [
        ("c4_cvae", {"split": "validation"}, "not on the test split with N = 8"),
        ("c4_cvae", {"samples": 16}, "not on the test split with N = 8"),
        ("c4_cvae", {"kind": "mse"}, "is of a mse model"),
        ("c4_mse", {}, "is of a cvae model"),
        ("coverage", {}, "not on the test split with N = 16"),
    ],
)
def test_runs_of_c4_and_of_the_coverage_must_fit_their_role(
    script: ModuleType, runs: Runs, role: str, arguments: dict[str, Any], message: str
) -> None:
    name = runs.judge("judged", "s0", (0.5, 0.6), **arguments)

    with pytest.raises(script.ReportError, match=message):
        script.criteria(runs.report(**{role: [name]}), runs.runs_dir)


def test_runs_of_c4_must_judge_the_models_of_the_roles_once_on_one_dataset(
    script: ModuleType, runs: Runs
) -> None:
    # A CVAE model of the config that is not one of the roles, such as an ablation.
    ablation = runs.judge("ablation", "x0", (0.5, 0.6))
    twice = [runs.judge(f"twice_{index}", "s0", (0.5, 0.6)) for index in (0, 1)]
    other = runs.judge("other", "s1", (0.5, 0.6), content_hash="g")

    with pytest.raises(script.ReportError, match="not a model of"):
        script.criteria(runs.report(c4_cvae=[ablation]), runs.runs_dir)
    with pytest.raises(script.ReportError, match="judged twice"):
        script.criteria(runs.report(c4_cvae=twice), runs.runs_dir)
    with pytest.raises(script.ReportError, match="different datasets"):
        script.criteria(runs.report(c4_cvae=[twice[0], other]), runs.runs_dir)
    # The test split of another set, such as an OOD set, than the models were trained on.
    ood = runs.judge("ood", "s0", (0.5, 0.6), content_hash="ood", trained_on="h")
    with pytest.raises(script.ReportError, match="another dataset than it was trained on"):
        script.criteria(runs.report(c4_cvae=[ood]), runs.runs_dir)
    # The coverage on another dataset than C4.
    coverage_other = runs.judge("coverage_other", "s1", (0.5, 0.6), samples=16, content_hash="g")
    with pytest.raises(script.ReportError, match="different datasets"):
        script.criteria(runs.report(c4_cvae=[twice[0]], coverage=[coverage_other]), runs.runs_dir)
    coverage = runs.judge("coverage", "s0", (0.5, 0.6), samples=16)
    _, tables = script.criteria(runs.report(coverage=[coverage]), runs.runs_dir)
    assert tables["coverage"][0]["class_coverage"] == {"rate": 0.6}


def inference_run(
    runs: Runs, name: str, setting: str, model: str, samples: int, planner_seed: int = 0
) -> str:
    evaluation = yaml.safe_load(runs.evaluation_file.read_text(encoding="utf-8"))
    config = {
        "script": "measure_inference.py",
        "evaluation": evaluation,
        "setting": setting,
        "model": model,
        "training_run": str(runs.expected["models"][model].training_run),
        "samples": samples,
        "planner_seed": planner_seed,
    }
    return runs.write(name, config, {"devices": {}, "load_average": None})


def test_inference_runs_must_time_a_setting_and_model_of_the_roles(
    script: ModuleType, runs: Runs
) -> None:
    good = inference_run(runs, "good", "hybrid", "s0", 4)

    _, tables = script.criteria(runs.report(inference=[good]), runs.runs_dir)

    assert tables["inference"][0]["setting"] == "hybrid"
    for name, setting, model, samples, seed in (
        ("other_setting", "il_n8", "s0", 8, 0),
        ("other_model", "il_n4", "m0", 4, 0),
        ("other_samples", "il_n4", "s0", 8, 0),
        ("other_seed", "il_n4", "s0", 4, 3),
    ):
        refused = inference_run(runs, name, setting, model, samples, seed)
        with pytest.raises(script.ReportError, match="inference"):
            script.criteria(runs.report(inference=[refused]), runs.runs_dir)


def reproduction_pair(runs: Runs, method: str, setting: str, model: str | None) -> dict[str, str]:
    # The configs alone: the roles are checked before the queries are read.
    for name in ("first", "repeat"):
        runs.evaluate(f"{name}_{setting}", setting, model)
    return {"method": method, "first": f"first_{setting}", "repeat": f"repeat_{setting}"}


def test_reproduction_pairs_must_be_runs_of_the_roles_that_measured_the_same(
    script: ModuleType, runs: Runs
) -> None:
    wrong_setting = reproduction_pair(runs, "il", "il_n8", "s0")
    with pytest.raises(script.ReportError, match="not of the roles"):
        script.reproductions(runs.report(reproduction=[wrong_setting]), runs.runs_dir)
    runs.evaluate("rrt_seed_1", "rrt_p1")
    mixed = {"method": "rrt_connect", "first": runs.evaluate("rrt_seed_0", "rrt_p0")}
    mixed["repeat"] = "rrt_seed_1"
    with pytest.raises(script.ReportError, match="measured different things"):
        script.reproductions(runs.report(reproduction=[mixed]), runs.runs_dir)
    with pytest.raises(script.ReportError, match="has 100 scenes, not 50"):
        pair = reproduction_pair(runs, "rrt_connect", "rrt_p0", None)
        script.reproductions(
            runs.report({"reproduction_scenes": 50}, reproduction=[pair]), runs.runs_dir
        )


def test_c5_needs_every_run_traced_and_a_matching_pair_of_every_method(
    script: ModuleType,
) -> None:
    traced = [{"traced": True}, {"traced": True}]
    checks = [{"method": method, "passed": True} for method in ("rrt_connect", "il", "il_hybrid")]

    assert script.verdict_c5(traced, checks)["passed"]
    two = script.verdict_c5(traced, checks[:2])
    assert two["incomplete"] and not two["passed"] and two["traced"]
    assert not script.verdict_c5([{"traced": False}], checks)["passed"]
    failed = [*checks[:2], {"method": "il_hybrid", "passed": False}]
    assert not script.verdict_c5(traced, failed)["passed"]


def _rate(count: int) -> dict:
    return {"count": count, "total": 1000, "rate": count / 1000, "interval": [0.8, 0.9]}


def test_report_names_the_methods_for_readers_and_shows_every_table(script: ModuleType) -> None:
    verdicts = {
        "C1": {
            "seeds": [{"run": "x_s0", "rate": _rate(1000), "share_of_rrt": 1.0}],
            "passed": True,
        },
        "C2": {"timings": [{"seeds": [{"run": "x_s0", "speedup": 16.42}]}], "passed": True},
        "C3": {"seeds": [{"run": "x_s1", "rate": _rate(853)}], "passed": False},
        "C4": {
            "per_sample_success": {
                "cvae": [{"run": "c4_cvae_s0", "rate": 0.5}],
                "mse": [{"run": "c4_mse_s0", "rate": 0.15}],
                "worst_cvae": 0.5,
                "best_mse": 0.15,
            },
            "class_coverage": {
                "cvae": [{"run": "c4_cvae_s0", "rate": 0.57}],
                "mse": [{"run": "c4_mse_s0", "rate": 0.09}],
                "worst_cvae": 0.57,
                "best_mse": 0.09,
            },
            "passed": True,
        },
        "C5": script._missing(reproduction=["il"]),
    }
    row = {
        "setting": "il_n1",
        "success": _rate(153),
        "planning_time_s": {"median": 0.015, "p95": 0.03},
    }
    tables = {
        "final_test": [
            row | {"run": "rrt", "method": "rrt_connect", "model": None, "model_kind": None},
        ],
        "mse_planner": [
            row | {"run": "mse", "method": "il", "model": "mse_s0", "model_kind": "mse"}
        ],
        "coverage": [
            {
                "run": "coverage_s0",
                "training_run": "train_s0",
                "samples": 16,
                "class_coverage": {"rate": 0.666, "interval": [0.636, 0.695], "scenes": 1000},
            }
        ],
        "inference": [
            {
                "run": "inference_s0",
                "model": "s0",
                "samples": 16,
                "devices": {
                    "cpu": {"available": True, "time_s": {"median": 0.000193, "p95": 0.000199}},
                    "mps": {"available": False},
                },
            }
        ],
    }
    checks = [
        {
            "method": "il_hybrid",
            "first": "first",
            "repeat": "repeat",
            "queries": 50,
            "verdicts_differ": [],
            "clock_cut": [121005, 121016],
            "paths_differ_without_a_cut": [],
            "passed": True,
        }
    ]

    text = script.markdown(verdicts, tables, checks)

    assert "| C1 | pass | s0 100.0 % (100.0 % of RRT-Connect) |" in text
    assert "| C2 | pass | s0 16.42x |" in text
    assert "| C3 | fail | s1 85.3 % |" in text
    assert "worst CVAE 50.0 %, best MSE 15.0 %" in text
    assert "| C5 | incomplete | – |" in text
    assert "| rrt | RRT-Connect (baseline) | il_n1 | – | 153/1000 (15.3 %, 80.0–90.0) |" in text
    assert "| mse | MoveFree-IL (MSE) | il_n1 | mse_s0 |" in text
    assert "| CVAE | c4_cvae_s0 | 50.0 % | 57.0 % |" in text
    assert "| MSE | c4_mse_s0 | 15.0 % | 9.0 % |" in text
    assert "## Coverage of the homotopy classes by N = 16 candidates" in text
    assert "| coverage_s0 | train_s0 | 66.6 % (63.6–69.5, 1000 scenes) |" in text
    assert (
        "| MoveFree-IL-Hybrid (CVAE) | first | repeat | 50 | 0 | 121005, 121016 | 0 | True |"
        in text
    )
    assert "| inference_s0 | s0 | 16 | cpu | 0.193 / 0.199 | – |" in text
    assert "| inference_s0 | s0 | 16 | mps | unavailable | – |" in text


def test_verdict_without_its_numbers_stops_the_report(script: ModuleType) -> None:
    complete = {"C3": {"passed": True}}
    with pytest.raises(script.ReportError, match="the verdict of C3 lacks its numbers"):
        script.markdown(complete, {}, [])

    c4 = {"C4": {"per_sample_success": {"cvae": []}, "passed": True}}
    with pytest.raises(script.ReportError, match="the verdict of C4 lacks"):
        script.markdown(c4, {}, [])


def test_incomplete_c4_has_a_dash_and_no_table(script: ModuleType) -> None:
    text = script.markdown({"C4": script._missing(c4_mse=["s0"])}, {}, [])

    assert "| C4 | incomplete | – |" in text
    assert "## C4:" not in text
