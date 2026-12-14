"""Tests of scripts/analyze_path_quality.py on a hand-made report and evaluation runs."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import yaml

from movefree.bench.stored import PathStore
from movefree.config import (
    CollisionConfig,
    RobotConfig,
    SceneConfig,
    from_dict,
    load_config,
    to_data,
)
from movefree.optim import PathSpline, Trajectory, spline_configurations
from movefree.planning import path_length
from movefree.scenes import SceneGenerator

REPORT = "2026-01-01_0000_final_report"
START = np.array([0.0, -1.2, 1.2, -1.5, -1.5, 0.0])
GOAL = np.array([1.0, -1.0, 1.0, -1.5, -1.5, 0.3])
# The paths of the hand-made runs: waypoints, the bend at the middle [rad], duration [s].
RRT_PATH = (4, 0.0, 2.0)
REPAIRED = (22, 0.4, 3.0)
HYBRID_NAME = "MoveFree-IL-Hybrid (CVAE)"
FALLBACK = (5, -0.1, 2.5)


def straight(count: int, bend: float = 0.0) -> np.ndarray:
    """A path of ``count`` waypoints from START to GOAL, bent at its middle by ``bend`` [rad]."""
    fractions = np.linspace(0.0, 1.0, count)[:, None]
    path = START + fractions * (GOAL - START)
    path[:, 1] += bend * np.sin(np.pi * fractions[:, 0])
    return path


def trajectory(path: np.ndarray, duration: float) -> Trajectory:
    """A trajectory through the waypoints that takes ``duration`` [s]."""
    spline = PathSpline(parameters=np.linspace(0.0, 1.0, len(path)), knots=path)
    speed = 1.0 / duration
    return Trajectory(spline, np.array([0.0, 1.0]), np.array([speed, speed]))


def learned(seed: int, bend: float = 0.2) -> tuple[int, float, float]:
    """The path of a learned model of a seed: 16 waypoints, a little slower for every seed."""
    return 16, bend, 1.5 + 0.1 * seed


@pytest.fixture(scope="module")
def script(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("analyze_path_quality")


@pytest.fixture(scope="module")
def resolved(repo_root: Path) -> dict:
    """The parts of the config of an evaluation run that the analysis reads."""
    configs = repo_root / "configs"
    return {
        "robot": to_data(load_config(configs / "robots" / "ur5e.yaml", RobotConfig)),
        "scenes": to_data(load_config(configs / "scenes" / "train.yaml", SceneConfig)),
        "collision": to_data(load_config(configs / "collision" / "checker.yaml", CollisionConfig)),
    }


def write_run(
    runs_dir: Path,
    name: str,
    method: str,
    resolved: dict,
    solved: dict[int, tuple[tuple[int, float, float], str | None]],
    *,
    planner_seed: int = 0,
    failed: tuple[int, ...] = (),
    record_changes: dict | None = None,
) -> dict:
    """A finished run of evaluate.py; returns its row in a table of the report."""
    run_dir = runs_dir / name
    run_dir.mkdir(parents=True)
    config = {
        "script": "evaluate.py",
        "method": method,
        "evaluation": {"planner_seed": planner_seed},
        **resolved,
    }
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    store = PathStore(dof=6)
    records = [{"scene_seed": 99, "warmup": True, "success": True}]
    for seed, ((count, bend, duration), stage) in solved.items():
        path = straight(count, bend)
        timed = trajectory(path, duration)
        store.add(seed, SimpleNamespace(path=path, trajectory=timed))
        records.append(
            {
                "scene_seed": seed,
                "warmup": False,
                "success": True,
                "status": "success",
                "stage": stage,
                # RRT-Connect plans slower than the learned methods.
                "planning_time": 0.4 if method == "rrt_connect" else 0.01,
                "path_length": path_length(path),
                "waypoints": len(path),
                "duration": timed.duration,
                "spline_time": 0.02,
                "time_parametrization_time": 0.005,
            }
            | (record_changes or {}).get(seed, {})
        )
    records.extend(
        {
            "scene_seed": seed,
            "warmup": False,
            "success": False,
            "status": "no_free_candidate",
            "stage": None,
            "planning_time": 0.003,
        }
        for seed in failed
    )
    store.write(run_dir / "paths.npz")
    (run_dir / "queries.jsonl").write_text(
        "".join(json.dumps(line) + "\n" for line in records), encoding="utf-8"
    )
    learned_method = method != "rrt_connect"
    return {
        "run": name,
        "method": method,
        "model": name.rsplit("_", 1)[-1] if learned_method else None,
        "model_kind": "cvae" if learned_method else None,
        "planner_seed": planner_seed,
    }


def write_report(runs_dir: Path, resolved: dict, **record_changes: dict) -> None:
    """A final report with a test set of two pairings and an OOD set with one RRT-Connect run.

    Test set, per model seed: RRT-Connect solves scenes 1 to 4; MoveFree-IL solves 1
    and 2; MoveFree-IL-Hybrid ends 1 and 2 with a candidate that passed (in scene 2
    another one than MoveFree-IL's), repairs 3 and falls back on 4. The learned paths
    of model seed s1 take longer than those of s0.

    OOD set: RRT-Connect solves 4, 5 and 6 and fails 3; MoveFree-IL of s0 solves 4;
    MoveFree-IL-Hybrid repairs 3, 4 and 5 and falls back on 6. Of the repaired scenes,
    only 5 was solved by RRT-Connect and not by MoveFree-IL.
    """
    tables: dict[str, list] = {"test": [], "ood": []}
    for seed in (0, 1):
        tables["test"].append(
            write_run(
                runs_dir,
                f"2026-01-01_000{seed + 1}_test_rrt_connect_p{seed}",
                "rrt_connect",
                resolved,
                {scene: (RRT_PATH, None) for scene in (1, 2, 3, 4)},
                planner_seed=seed,
                record_changes=record_changes.get("rrt"),
            )
        )
        tables["test"].append(
            write_run(
                runs_dir,
                f"2026-01-01_001{seed}_test_il_s{seed}",
                "il",
                resolved,
                {scene: (learned(seed), None) for scene in (1, 2)},
                failed=(3, 4),
            )
        )
        tables["test"].append(
            write_run(
                runs_dir,
                f"2026-01-01_002{seed}_test_il_hybrid_s{seed}",
                "il_hybrid",
                resolved,
                {
                    1: (learned(seed), "check"),
                    2: (learned(seed, bend=0.25), "check"),
                    3: (REPAIRED, "repair"),
                    4: (FALLBACK, "fallback"),
                },
            )
        )
    tables["ood"].append(
        write_run(
            runs_dir,
            "2026-01-01_0030_ood_rrt_connect_p0",
            "rrt_connect",
            resolved,
            {scene: (RRT_PATH, None) for scene in (4, 5, 6)},
            failed=(3,),
        )
    )
    for seed in (0, 1):
        tables["ood"].append(
            write_run(
                runs_dir,
                f"2026-01-01_004{seed}_ood_il_s{seed}",
                "il",
                resolved,
                {4: (learned(seed), None)} if seed == 0 else {},
                failed=(3, 5, 6) if seed == 0 else (3, 4, 5, 6),
            )
        )
        tables["ood"].append(
            write_run(
                runs_dir,
                f"2026-01-01_005{seed}_ood_il_hybrid_s{seed}",
                "il_hybrid",
                resolved,
                {
                    3: (REPAIRED, "repair"),
                    4: (REPAIRED, "repair"),
                    5: (REPAIRED, "repair"),
                    6: (FALLBACK, "fallback"),
                },
            )
        )
    report_dir = runs_dir / REPORT
    report_dir.mkdir()
    (report_dir / "config.yaml").write_text(
        yaml.safe_dump({"script": "report_final.py"}), encoding="utf-8"
    )
    (report_dir / "metrics.json").write_text(json.dumps({"tables": tables}), encoding="utf-8")


def write_config(tmp_path: Path, **examples: object) -> Path:
    data = {
        "report_run": REPORT,
        "sets": ["test", "ood"],
        "percentile": 95,
        "examples": {
            "table": "test",
            "model": "s0",
            "planner_seed": 0,
            "passages": ["left", "under"],
            "levels": [["rrt_connect", "il", "il_hybrid"], ["rrt_connect"]],
            "ood_table": "ood",
            "ood_stage": "repair",
        }
        | examples,
    }
    path = tmp_path / "path_quality.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


@pytest.fixture
def stub_passages(script: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    """How the hand-made paths pass the box: scene 1 left for all, scene 2 under for RRT-Connect."""
    table = {
        1: dict.fromkeys(("rrt_connect", "il", "il_hybrid"), "left"),
        2: {"rrt_connect": "under", "il": "over", "il_hybrid": "over"},
        5: {"rrt_connect": "right", "il_hybrid": "right"},
    }
    monkeypatch.setattr(script, "passages_of", lambda runs, root: lambda seed: table[seed])


def run_main(script: ModuleType, tmp_path: Path, config: Path) -> int:
    return script.main(
        ["--config", str(config), "--name", "path_quality", "--runs-dir", str(tmp_path / "runs")]
    )


def finished(tmp_path: Path) -> tuple[Path, dict]:
    """The run of the analysis and its metrics."""
    (run_dir,) = (tmp_path / "runs").glob("*_path_quality")
    return run_dir, json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))


def test_methods_are_compared_on_paired_queries_of_the_same_model_and_planner_seed(
    script: ModuleType, resolved: dict, stub_passages: None, tmp_path: Path
) -> None:
    write_report(tmp_path / "runs", resolved)

    assert run_main(script, tmp_path, write_config(tmp_path)) == 0

    _, metrics = finished(tmp_path)
    test = metrics["sets"]["test"]
    pairings = test["pairings"]
    assert [(pairing["model"], pairing["planner_seed"]) for pairing in pairings] == [
        ("s0", 0),
        ("s1", 1),
    ]
    assert [pairing["runs"]["il_hybrid"] for pairing in pairings] == [
        "2026-01-01_0020_test_il_hybrid_s0",
        "2026-01-01_0021_test_il_hybrid_s1",
    ]
    for seed, pairing in enumerate(pairings):
        three = pairing["three_way"]
        assert three["paired"] == 2 and pairing["two_way"]["paired"] == 4
        # The numbers of every pairing are those of its own model seed.
        assert three["methods"]["il"]["duration"]["median"] == pytest.approx(1.5 + 0.1 * seed)
        # In scene 2 the hybrid took another candidate than MoveFree-IL.
        assert pairing["hybrid_same_as_il"] == 1
        assert list(pairing["two_way_by_stage"]) == ["check", "repair", "fallback"]
    repair = pairings[0]["two_way_by_stage"]["repair"]
    assert repair["queries"] == 1
    assert repair["methods"]["il_hybrid"]["duration"]["median"] == pytest.approx(3.0)
    assert repair["methods"]["il_hybrid"]["waypoints"]["median"] == 22.0
    assert repair["methods"]["rrt_connect"]["duration"]["median"] == pytest.approx(2.0)
    # The end-to-end time of a query: planning + spline and timing + duration.
    assert repair["methods"]["il_hybrid"]["end_to_end"]["median"] == pytest.approx(3.035)
    assert repair["methods"]["rrt_connect"]["end_to_end"]["median"] == pytest.approx(2.425)
    assert repair["methods"]["rrt_connect"]["planning_time"]["median"] == pytest.approx(0.4)
    assert repair["methods"]["rrt_connect"]["postprocessing_time"]["median"] == pytest.approx(0.025)
    three = test["mean"]["three_way"]
    assert three["pairings"] == 2 and three["paired"] == 2.0
    assert three["methods"]["il"]["duration"]["median"] == pytest.approx(1.55)
    assert three["methods"]["il"]["waypoints"]["median"] == 16.0
    assert three["methods"]["rrt_connect"]["waypoints"]["median"] == 4.0
    stages = test["mean"]["two_way_by_stage"]
    assert list(stages) == ["check", "repair", "fallback"]
    assert stages["repair"]["pairings"] == 2 and stages["repair"]["paired"] == 1.0
    assert "seeds" not in pairings[0]["three_way"]
    # The OOD set has one run of RRT-Connect, paired with every model seed.
    ood = metrics["sets"]["ood"]
    assert [pairing["runs"]["rrt_connect"] for pairing in ood["pairings"]] == [
        "2026-01-01_0030_ood_rrt_connect_p0"
    ] * 2
    assert [pairing["three_way"]["paired"] for pairing in ood["pairings"]] == [1, 0]
    assert ood["mean"]["three_way"]["pairings"] == 1
    assert ood["mean"]["two_way"]["paired"] == 3.0
    # On the OOD set no query ended with a candidate that passed the check.
    assert list(ood["mean"]["two_way_by_stage"]) == ["repair", "fallback"]


def test_numbers_of_a_query_are_those_of_its_executed_motion_at_the_samples_of_the_judge(
    script: ModuleType, resolved: dict, stub_passages: None, tmp_path: Path
) -> None:
    write_report(tmp_path / "runs", resolved)
    assert run_main(script, tmp_path, write_config(tmp_path)) == 0
    run_dir, _ = finished(tmp_path)

    lines = [json.loads(line) for line in (run_dir / "quality.jsonl").read_text().splitlines()]
    (entry,) = [
        line
        for line in lines
        if line["run"] == "2026-01-01_0020_test_il_hybrid_s0" and line["scene_seed"] == 3
    ]
    # Computed here from the stored path, the step of the judge and the forward kinematics.
    path = straight(REPAIRED[0], REPAIRED[1])
    max_joint_step = resolved["collision"]["max_joint_step"]
    samples = spline_configurations(trajectory(path, REPAIRED[2]).spline, max_joint_step)
    tool = script.ToolPaths(script.REPO_ROOT).of(resolved["robot"])(samples)
    assert entry["joint_length"] == pytest.approx(
        np.linalg.norm(np.diff(samples, axis=0), axis=1).sum(), rel=1e-12
    )
    assert entry["tcp_length"] == pytest.approx(
        np.linalg.norm(np.diff(tool, axis=0), axis=1).sum(), rel=1e-12
    )
    assert entry["duration"] == pytest.approx(REPAIRED[2])
    assert (entry["waypoints"], entry["stage"], entry["set"]) == (22, "repair", "test")
    # Test: 2 x (4 + 2 + 4) solved queries; OOD: 3 + (1 + 4) + (0 + 4).
    assert len(lines) == 20 + 12


def test_examples_follow_the_rule_and_the_report_has_every_table(
    script: ModuleType, resolved: dict, stub_passages: None, tmp_path: Path
) -> None:
    write_report(tmp_path / "runs", resolved)
    assert run_main(script, tmp_path, write_config(tmp_path)) == 0
    run_dir, metrics = finished(tmp_path)

    scenes = metrics["examples"]["scenes"]
    assert list(scenes) == ["left", "under", "ood"]
    assert (scenes["left"]["scene_seed"], scenes["left"]["level"]) == (1, 0)
    # No scene has all three under; RRT-Connect alone passes under in scene 2.
    assert (scenes["under"]["scene_seed"], scenes["under"]["level"]) == (2, 1)
    assert scenes["under"]["level_methods"] == ["rrt_connect"]
    # Scene 3 was not solved by RRT-Connect, scene 4 was solved by MoveFree-IL.
    ood = scenes["ood"]["methods"]
    assert scenes["ood"]["scene_seed"] == 5
    assert ood["il"]["success"] is False and ood["il"]["quality"] is None
    assert ood["il_hybrid"]["stage"] == "repair" and ood["il_hybrid"]["passage"] == "right"
    assert ood["il_hybrid"]["quality"]["waypoints"] == 22
    assert ood["rrt_connect"]["run"] == "2026-01-01_0030_ood_rrt_connect_p0"
    text = (run_dir / "report.md").read_text(encoding="utf-8")
    assert "MoveFree-IL-Hybrid (CVAE)" in text and "fell back (RRT-Connect paths)" in text
    assert "| left, test 1 | RRT-Connect (baseline) | left |" in text
    assert "16 waypoints" not in text
    # The end-to-end table: a row per stage and method, then the total of all queries.
    assert "| Stage | Pairings | Queries | Method | Planning [s], median / p95 |" in text
    assert "summed per query before its median" in text
    mean = metrics["sets"]["test"]["mean"]

    def end_to_end_row(title: str, split: dict, method: str, name: str) -> str:
        numbers = split["methods"][method]
        cells = [
            f"{numbers[time]['median']:.{script.DECIMALS[time]}f} / "
            f"{numbers[time]['p95']:.{script.DECIMALS[time]}f}"
            for time in ("planning_time", "postprocessing_time", "duration", "end_to_end")
        ]
        head = [title, str(split["pairings"]), f"{split['paired']:.1f}", name]
        return "| " + " | ".join([*head, *cells]) + " |"

    lines = text.splitlines()
    for method, name in (("rrt_connect", "RRT-Connect (baseline)"), ("il_hybrid", HYBRID_NAME)):
        assert end_to_end_row("all", mean["two_way"], method, name) in lines
        repair = mean["two_way_by_stage"]["repair"]
        assert end_to_end_row("repaired", repair, method, name) in lines
    # One quality line per solved query, with its end-to-end time.
    entry = json.loads((run_dir / "quality.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert entry["end_to_end"] == pytest.approx(
        entry["planning_time"] + entry["postprocessing_time"] + entry["duration"]
    )
    assert script.statistics_table({}, "p95") == ["No query was solved by every method."]
    assert (run_dir / "config.yaml").is_file() and (run_dir / "git_commit.txt").is_file()


@pytest.mark.parametrize(
    ("examples", "message"),
    [
        ({"passages": ["over"]}, "passes the box over"),
        ({"passages": ["sideways"]}, "sideways"),
        ({"ood_stage": "check"}, "rule of the OOD scene"),
        ({"model": "s7"}, "expected one run"),
    ],
)
def test_a_rule_that_finds_no_scene_writes_no_run(
    examples: dict,
    message: str,
    script: ModuleType,
    resolved: dict,
    stub_passages: None,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    write_report(tmp_path / "runs", resolved)

    assert run_main(script, tmp_path, write_config(tmp_path, **examples)) == 1

    assert message in caplog.text
    assert not list((tmp_path / "runs").glob("*_path_quality"))


def test_a_stored_path_that_is_not_the_one_of_its_record_writes_no_run(
    script: ModuleType,
    resolved: dict,
    stub_passages: None,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    write_report(tmp_path / "runs", resolved, rrt={3: {"duration": 9.0}})

    assert run_main(script, tmp_path, write_config(tmp_path)) == 1

    assert "scene 3: the stored path gives duration" in caplog.text
    assert not list((tmp_path / "runs").glob("*_path_quality"))


def test_runs_that_are_not_those_of_a_report_are_refused(
    script: ModuleType,
    resolved: dict,
    stub_passages: None,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    runs_dir = tmp_path / "runs"
    write_report(runs_dir, resolved)
    config = write_config(tmp_path)
    report_config = runs_dir / REPORT / "config.yaml"
    report_metrics = runs_dir / REPORT / "metrics.json"
    tables = json.loads(report_metrics.read_text(encoding="utf-8"))["tables"]

    report_config.write_text(yaml.safe_dump({"script": "evaluate.py"}), encoding="utf-8")
    assert run_main(script, tmp_path, config) == 1
    assert "is not a run of report_final.py" in caplog.text

    report_config.write_text(yaml.safe_dump({"script": "report_final.py"}), encoding="utf-8")
    mse = [row | {"model_kind": "mse"} if row["method"] == "il" else row for row in tables["test"]]
    report_metrics.write_text(json.dumps({"tables": tables | {"test": mse}}), encoding="utf-8")
    assert run_main(script, tmp_path, config) == 1
    assert "of the kind mse, not cvae" in caplog.text

    report_metrics.write_text(json.dumps({"tables": tables}), encoding="utf-8")
    run_config = runs_dir / "2026-01-01_0010_test_il_s0" / "config.yaml"
    data = yaml.safe_load(run_config.read_text(encoding="utf-8"))
    run_config.write_text(yaml.safe_dump(data | {"method": "il_hybrid"}), encoding="utf-8")
    assert run_main(script, tmp_path, config) == 1
    assert "is of the method il_hybrid, not il" in caplog.text

    run_config.write_text(yaml.safe_dump(data | {"script": "train.py"}), encoding="utf-8")
    assert run_main(script, tmp_path, config) == 1
    assert "is not a run of evaluate.py" in caplog.text
    assert not list(runs_dir.glob("*_path_quality"))


def test_model_seeds_are_paired_with_the_planner_seed_of_their_number(script: ModuleType) -> None:
    def run(seed: int) -> SimpleNamespace:
        return SimpleNamespace(planner_seed=seed)

    assert [script.model_seed(name) for name in ("s0", "s2", "s10")] == [0, 2, 10]
    for name in ("seed2", "s02", "2", None):
        with pytest.raises(script.AnalysisError, match="named s<seed>"):
            script.model_seed(name)
    rrt = [run(0), run(1), run(2)]
    assert script.baseline(rrt, 2) is rrt[2]
    # A set with one run of RRT-Connect pairs it with every model seed.
    assert script.baseline(rrt[:1], 2) is rrt[0]
    with pytest.raises(script.AnalysisError, match="no run of planner seed 3"):
        script.baseline(rrt, 3)
    # Models s0 and s2: s2 is paired with p2, not with the second run.
    by_method = {
        "rrt_connect": rrt,
        "il": [SimpleNamespace(model="s0"), SimpleNamespace(model="s2")],
        "il_hybrid": [SimpleNamespace(model="s2"), SimpleNamespace(model="s0")],
    }
    paired = script.pairings(by_method)
    assert [(runs["rrt_connect"].planner_seed, runs["il_hybrid"].model) for runs in paired] == [
        (0, "s0"),
        (2, "s2"),
    ]


def test_tool_of_a_query_is_taken_at_the_samples_of_the_judge(
    script: ModuleType, resolved: dict, tmp_path: Path
) -> None:
    runs_dir = tmp_path / "runs"
    row = write_run(runs_dir, "2026-01-01_0099_run_s0", "il", resolved, {7: (REPAIRED, None)})

    run = script.read_run(runs_dir, row, script.ToolPaths(script.REPO_ROOT))

    max_joint_step = resolved["collision"]["max_joint_step"]
    samples = spline_configurations(run.stored[7].trajectory.spline, max_joint_step)
    assert run.max_joint_step == max_joint_step
    np.testing.assert_array_equal(run.tool(7), run.tool_of(samples))
    assert len(run.tool(7)) == len(samples) > REPAIRED[0]


def test_passages_are_those_of_the_tool_around_the_box_of_the_generated_scene(
    script: ModuleType, resolved: dict, repo_root: Path
) -> None:
    seed = 121000
    generator = SceneGenerator(
        from_dict(RobotConfig, resolved["robot"]),
        from_dict(SceneConfig, resolved["scenes"]),
        from_dict(CollisionConfig, resolved["collision"]),
        repo_root,
    )
    (box,) = generator.generate(seed).obstacles
    center = np.array(box.position)
    reach = 2.0 * max(box.size)
    along = np.linspace(-reach, reach, 41)
    above = np.column_stack(
        [center[0] + along, np.full(41, center[1]), np.full(41, center[2] + reach)]
    )
    below = above.copy()
    below[:, 2] = center[2] - reach

    def run(tool: np.ndarray, solved: bool = True) -> SimpleNamespace:
        return SimpleNamespace(
            config={"script": "evaluate.py", **resolved},
            quality={seed: None} if solved else {},
            tool=lambda scene: tool,
        )

    runs = {
        "rrt_connect": run(above),
        "il": run(below, solved=False),
        "il_hybrid": run(below),
    }

    passages = script.passages_of(runs, repo_root)(seed)

    # A method that did not solve the scene has no passage.
    assert passages == {"rrt_connect": "over", "il_hybrid": "under"}
