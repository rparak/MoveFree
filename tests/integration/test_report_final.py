"""The final report end to end, on short runs of RRT-Connect made by the benchmark script."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import yaml

from movefree.config import RobotConfig

EVALUATION = {
    "method": "rrt_connect",
    "robot": "robots/ur5e.yaml",
    "scenes": "scenes/train.yaml",
    "collision": "collision/checker.yaml",
    "planner": "planners/rrt_connect.yaml",
    "postprocessing": "planners/postprocessing.yaml",
    "first_scene_seed": 800,
    "scene_count": 3,
    "planner_seed": 0,
    "warmup_queries": 0,
    "goal_tolerance": 1e-9,
    "trajectory_check_time_step": 0.00037,
    # The models that the roles name; no learned run is made.
    "models": [
        {"name": "s0", "training_run": "runs/unused_cvae_s0"},
        {"name": "mse_s0", "training_run": "runs/unused_mse_s0"},
    ],
    "settings": [
        {
            "name": f"rrt_p{seed}",
            "method": "rrt_connect",
            "planner": "planners/rrt_connect.yaml",
            "planner_seed": seed,
        }
        for seed in (0, 1)
    ],
}
CRITERIA = {"c1_share": 0.99, "c2_speedup": 5.0, "c3_rate": 0.8, "confidence_level": 0.95}


def run_script(repo_root: Path, script: str, *arguments: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(repo_root / "scripts" / script), *arguments],
        capture_output=True,
        text=True,
        check=False,
    )


def test_report_checks_the_runs_of_their_roles_and_reproduces_a_run(
    ur5e: RobotConfig, repo_root: Path, tmp_path: Path
) -> None:
    config = tmp_path / "evaluation.yaml"
    config.write_text(yaml.safe_dump(EVALUATION), encoding="utf-8")
    runs_dir = tmp_path / "runs"
    for setting, name in (("rrt_p0", "first"), ("rrt_p0", "again"), ("rrt_p1", "other")):
        done = run_script(
            repo_root,
            "evaluate.py",
            *("--config", str(config), "--setting", setting, "--name", name),
            *("--runs-dir", str(runs_dir)),
        )
        assert done.returncode == 0, done.stderr
    runs = {path.name.split("_", 2)[2]: path.name for path in runs_dir.iterdir()}

    roles = {
        "final_test": str(config),
        "rrt_connect": ["rrt_p0", "rrt_p1"],
        "il": "il_n16",
        "il_hybrid": "il_hybrid_n16",
        "models": ["s0"],
        "mse_models": ["mse_s0"],
        "c4_samples": 8,
        "coverage_samples": 16,
        "split": "test",
        "reproduction": str(config),
        "reproduction_scenes": 3,
    }

    def report(
        name: str, role_changes: dict | None = None, **parts: object
    ) -> subprocess.CompletedProcess:
        file = tmp_path / f"{name}.yaml"
        data = {"criteria": CRITERIA, "roles": roles | (role_changes or {}), **parts}
        file.write_text(yaml.safe_dump(data), encoding="utf-8")
        return run_script(
            repo_root,
            "report_final.py",
            *("--config", str(file), "--name", name, "--runs-dir", str(runs_dir)),
        )

    pair = {"method": "rrt_connect", "first": runs["first"], "repeat": runs["again"]}
    # Named in the other order than the settings of the roles: the report sorts them.
    done = report(
        "report", final_test={"rrt_connect": [runs["other"], runs["first"]]}, reproduction=[pair]
    )

    assert done.returncode == 0, done.stderr
    (report_dir,) = (path for path in runs_dir.iterdir() if path.name.endswith("_report"))
    metrics = json.loads((report_dir / "metrics.json").read_text(encoding="utf-8"))
    # Without learned runs C1 to C4 are incomplete and do not pass; so is C5, with
    # a reproduction pair of RRT-Connect alone, though every named run traces.
    for name in ("C1", "C2", "C3", "C4", "C5"):
        verdict = metrics["criteria"][name]
        assert verdict["incomplete"] and not verdict["passed"], name
    # The runs trace, unless the tree of the test has changes that are not committed.
    traces = metrics["traceability"]
    assert metrics["criteria"]["C5"]["traced"] == all(trace["traced"] for trace in traces)
    for trace in traces:
        assert set(trace["problems"]) <= {"made from a modified work tree"}, trace
    assert [trace["run"] for trace in traces] == [
        runs["other"],
        runs["first"],
        runs["again"],
    ]
    assert {trace["seed"] for trace in traces} == {0, 1}
    # RRT-Connect planned the same scenes from the same seed: the same paths and verdicts.
    (check,) = metrics["reproduction"]
    assert check["queries"] == 3 and check["same_commit"]
    assert check["verdicts_differ"] == [] and check["paths_differ_without_a_cut"] == []
    assert check["passed"]
    rows = metrics["tables"]["final_test"]
    assert [(row["setting"], row["planner_seed"]) for row in rows] == [
        ("rrt_p0", 0),
        ("rrt_p1", 1),
    ]
    text = (report_dir / "report.md").read_text(encoding="utf-8")
    assert text.startswith("# Final report") and "| C1 | incomplete |" in text

    # A run in the place of another method, of a setting outside its role, the same
    # setting twice, or a reproduction on another number of scenes is refused, and
    # nothing is written.
    before = sorted(runs_dir.iterdir())
    wrong = report("wrong", final_test={"il": [runs["first"]]})
    outside = report(
        "outside", {"rrt_connect": ["rrt_p1"]}, final_test={"rrt_connect": [runs["first"]]}
    )
    twice = report("twice", final_test={"rrt_connect": [runs["first"], runs["again"]]})
    scenes = report("scenes", {"reproduction_scenes": 50}, reproduction=[pair])
    assert wrong.returncode == 1 and "is not a run of il" in wrong.stderr
    assert outside.returncode == 1 and "is of the setting rrt_p0" in outside.stderr
    assert twice.returncode == 1 and "repeat a setting" in twice.stderr
    assert scenes.returncode == 1 and "has 3 scenes, not 50" in scenes.stderr
    assert sorted(runs_dir.iterdir()) == before
