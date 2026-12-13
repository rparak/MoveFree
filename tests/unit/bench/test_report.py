"""Tests of the verdicts on C1 to C5 by the rules of the owner (docs/DECISIONS.md, 2026-12-08)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

from movefree.bench import StoredQuery
from movefree.bench.report import (
    ReportError,
    Successes,
    named_runs,
    reproduction,
    same_bits,
    same_stored,
    same_stored_bits,
    successes_of,
    trace_run,
    verdict_c1,
    verdict_c2,
    verdict_c3,
    verdict_c4,
)
from movefree.config import FinalReportConfig, load_config
from movefree.optim import PathSpline, Trajectory

LEVEL = 0.95


def test_successes_are_counted_over_the_queries_with_a_scene() -> None:
    metrics = {"queries": {"successes": 690, "count": 1000, "no_scene": 300}}

    assert successes_of(metrics) == Successes(690, 700)
    assert successes_of(metrics).rate == pytest.approx(690 / 700)


def named(*runs: Successes) -> list[tuple[str, Successes]]:
    return [(f"run{index}", run) for index, run in enumerate(runs)]


def test_c1_compares_every_model_seed_with_the_mean_of_rrt_connect() -> None:
    rrt = named(Successes(1000, 1000), Successes(1000, 1000), Successes(1000, 1000))
    # 99 % of the mean of 100 % is 99 %: a seed exactly on it passes.
    hybrid = named(Successes(990, 1000), Successes(995, 1000), Successes(1000, 1000))

    verdict = verdict_c1(hybrid, rrt, 0.99, LEVEL)

    assert verdict["rrt_connect_mean_rate"] == 1.0
    assert [seed["passed"] for seed in verdict["seeds"]] == [True, True, True]
    assert [seed["run"] for seed in verdict["seeds"]] == ["run0", "run1", "run2"]
    assert verdict["passed"]
    low, high = verdict["seeds"][0]["rate"]["interval"]
    assert low < 0.99 < high
    # One seed just below fails the criterion.
    failed = verdict_c1([("low", Successes(989, 1000)), *hybrid[1:]], rrt, 0.99, LEVEL)
    assert [seed["passed"] for seed in failed["seeds"]] == [False, True, True]
    assert not failed["passed"]
    # The mean of RRT-Connect is exact too: 99 % of the mean of 100, 99 and 98 % is 98.01 %.
    uneven = named(Successes(1000, 1000), Successes(990, 1000), Successes(980, 1000))
    assert verdict_c1(named(Successes(9801, 10000)), uneven, 0.99, LEVEL)["passed"]
    assert not verdict_c1(named(Successes(9800, 10000)), uneven, 0.99, LEVEL)["passed"]
    with pytest.raises(ReportError, match="C1 needs runs"):
        verdict_c1([], rrt, 0.99, LEVEL)
    with pytest.raises(ReportError, match="solved no query"):
        verdict_c1(hybrid, named(Successes(0, 1000)), 0.99, LEVEL)


def test_c2_must_pass_for_every_model_seed_in_every_timing() -> None:
    rrt = [("rrt0", 0.30), ("rrt1", 0.33), ("rrt2", 0.27)]
    # The mean of RRT-Connect is 0.30 s: IL-Hybrid needs a median of at most 0.06 s.
    first = ([("h0", 0.018), ("h1", 0.06), ("h2", 0.02)], rrt)

    once = verdict_c2([first], 5.0)

    assert once["passed"]
    assert once["timings"][0]["rrt_connect_mean_median_s"] == pytest.approx(0.30)
    assert [seed["speedup"] for seed in once["timings"][0]["seeds"]] == pytest.approx(
        [0.30 / 0.018, 5.0, 0.30 / 0.02]
    )
    assert once["timings"][0]["seeds"][1]["run"] == "h1"
    # The repeat fails for one seed, so C2 fails.
    repeat = ([("h0", 0.018), ("h1", 0.061), ("h2", 0.02)], rrt)
    twice = verdict_c2([first, repeat], 5.0)
    assert [timing["passed"] for timing in twice["timings"]] == [True, False]
    assert not twice["passed"]
    with pytest.raises(ReportError, match="at least one timing"):
        verdict_c2([], 5.0)
    with pytest.raises(ReportError, match="in every timing"):
        verdict_c2([([], rrt)], 5.0)
    with pytest.raises(ReportError, match="not positive"):
        verdict_c2([([("h0", 0.0)], rrt)], 5.0)


def test_c3_is_the_rate_itself_of_every_seed() -> None:
    # 80 % exactly passes; the interval is reported, not judged.
    verdict = verdict_c3(named(Successes(800, 1000), Successes(900, 1000)), 0.8, LEVEL)

    assert verdict["passed"]
    assert verdict["seeds"][0]["rate"]["interval"][0] < 0.8
    assert verdict["mean_rate"] == pytest.approx(0.85)
    assert not verdict_c3(named(Successes(799, 1000), Successes(900, 1000)), 0.8, LEVEL)["passed"]


def test_c4_needs_the_worst_cvae_seed_strictly_above_the_best_mse_seed_in_both_rates() -> None:
    cvae = [("c0", 0.45, 0.56), ("c1", 0.44, 0.55), ("c2", 0.48, 0.60)]
    mse = [("m0", 0.16, 0.10), ("m1", 0.17, 0.11), ("m2", 0.15, 0.09)]

    verdict = verdict_c4(cvae, mse)

    assert verdict["passed"]
    assert verdict["per_sample_success"]["worst_cvae"] == 0.44
    assert verdict["class_coverage"]["best_mse"] == 0.11
    assert verdict["per_sample_success"]["cvae_mean"] == pytest.approx(1.37 / 3)
    assert verdict["class_coverage"]["mse"][1] == {"run": "m1", "rate": 0.11}
    # A tie fails (owner, 2026-12-08), and so does either rate alone.
    assert not verdict_c4([("c", 0.17, 0.56)], mse)["passed"]
    coverage_tied = verdict_c4([("c", 0.45, 0.11)], mse)
    assert coverage_tied["per_sample_success"]["passed"]
    assert not coverage_tied["class_coverage"]["passed"] and not coverage_tied["passed"]


def stored(path: np.ndarray | None, velocities: np.ndarray | None = None) -> StoredQuery:
    if path is None:
        return StoredQuery(path=None, trajectory=None)
    if velocities is None:
        return StoredQuery(path=path, trajectory=None)
    spline = PathSpline(parameters=np.array([0.0, 1.0]), knots=path)
    trajectory = Trajectory(spline, np.array([0.0, 1.0]), velocities)
    return StoredQuery(path=path, trajectory=trajectory)


PATH = np.array([[0.0, 0.0], [1.0, 0.0]])


def record(seed: int, *, success: bool = True, cut: bool = False) -> dict:
    verdicts = {
        "success": success,
        "path_valid": success,
        "over_time_limit": False,
        "trajectory_reaches_goal": True,
        "trajectory_collision_free": True,
        "trajectory_within_limits": True,
        "trajectory_valid": True,
    }
    return {"scene_seed": seed, "clock_cut": cut, **verdicts}


def test_stored_queries_are_the_same_only_bit_for_bit() -> None:
    first = stored(PATH, np.array([0.5, 0.5]))

    assert same_stored(first, stored(PATH.copy(), np.array([0.5, 0.5])))
    assert not same_stored(first, stored(PATH + 1e-15, np.array([0.5, 0.5])))
    assert not same_stored(first, stored(PATH, np.array([0.5, 0.6])))
    assert not same_stored(first, stored(PATH))
    assert not same_stored(first, stored(None))
    assert same_stored(stored(None), stored(None))
    # The same motion at another time scale is another trajectory.
    spline = PathSpline(parameters=np.array([0.0, 1.0]), knots=PATH)
    slowed = Trajectory(spline, np.array([0.0, 1.0]), np.array([0.5, 0.5]), time_scale=2.0)
    assert not same_stored(first, StoredQuery(path=PATH, trajectory=slowed))


def test_reproduction_needs_the_same_verdicts_and_the_paths_of_the_queries_not_cut() -> None:
    first = [record(1), record(2), record(3, cut=True)]
    paths = {1: stored(PATH), 2: stored(PATH), 3: stored(PATH)}
    other = {1: stored(PATH), 2: stored(PATH), 3: stored(PATH + 0.5)}

    check = reproduction(first, [record(1), record(2), record(3)], paths, other)

    # The path of the cut query differs, which the rule allows; it is listed.
    assert check == {
        "queries": 3,
        "verdicts_differ": [],
        "clock_cut": [3],
        "paths_differ_without_a_cut": [],
        "passed": True,
    }
    # A cut in the repeat alone is a cut too.
    second = reproduction(
        first[:2] + [record(3)], [record(1), record(2), record(3, cut=True)], paths, other
    )
    assert second["clock_cut"] == [3] and second["passed"]
    # A verdict that differs fails, also for a cut query.
    failed = reproduction(first, [record(1), record(2), record(3, success=False)], paths, other)
    assert failed["verdicts_differ"] == [3] and not failed["passed"]
    # So does a path of a query without a cut.
    moved = reproduction(first, list(first), paths, {**other, 2: stored(PATH + 0.5)})
    assert moved["paths_differ_without_a_cut"] == [2] and not moved["passed"]
    with pytest.raises(ReportError, match="the same queries"):
        reproduction(first, first[:2], paths, other)
    with pytest.raises(ReportError, match="two records of one scene"):
        reproduction([*first, record(1)], first, paths, other)
    with pytest.raises(ReportError, match="has no"):
        reproduction([{"scene_seed": 1}], [record(1)], {1: stored(PATH)}, {1: stored(PATH)})


def test_same_bits_asks_for_the_same_dtype_shape_and_bytes() -> None:
    assert same_bits(PATH, PATH.copy())
    assert same_bits(None, None)
    assert not same_bits(PATH, None)
    # Equal as values, but not bit for bit.
    assert not same_bits(np.array([0.0]), np.array([-0.0]))
    assert not same_bits(np.zeros(2, dtype=np.int64), np.zeros(2))
    assert not same_bits(PATH, PATH.reshape(1, 4))
    assert not same_bits(PATH, np.nextafter(PATH, 3.0))


def ulp_up(values: np.ndarray) -> np.ndarray:
    """The values with the last one moved up by one unit in the last place.

    The last, since parameters and gridpoints must start at 0.
    """
    moved = np.array(values, dtype=float)
    moved.flat[-1] = np.nextafter(moved.flat[-1], np.inf)
    return moved


TIMED = {
    "path": PATH,
    "parameters": np.array([0.0, 1.0]),
    "knots": PATH,
    "gridpoints": np.array([0.0, 1.0]),
    "velocities": np.array([0.5, 0.5]),
    "time_scale": 1.0,
}


def timed(**changes: object) -> StoredQuery:
    """A stored query with a timed trajectory, its parts as in TIMED unless changed."""
    parts = TIMED | changes
    spline = PathSpline(parameters=parts["parameters"], knots=parts["knots"])
    trajectory = Trajectory(
        spline, parts["gridpoints"], parts["velocities"], time_scale=parts["time_scale"]
    )
    return StoredQuery(path=parts["path"], trajectory=trajectory)


@pytest.mark.parametrize("part", ["path", "parameters", "knots", "gridpoints", "velocities"])
def test_stored_queries_differ_in_their_bits_by_any_one_part(part: str) -> None:
    assert same_stored_bits(timed(), timed())
    assert not same_stored_bits(timed(), timed(**{part: ulp_up(TIMED[part])}))


def test_stored_queries_differ_in_their_bits_by_the_time_scale_or_a_missing_trajectory() -> None:
    assert not same_stored_bits(timed(), timed(time_scale=float(np.nextafter(1.0, 2.0))))
    assert not same_stored_bits(timed(), StoredQuery(path=PATH, trajectory=None))
    assert same_stored_bits(stored(None), stored(None))
    assert same_stored_bits(stored(PATH), stored(PATH.copy()))


def test_reproduction_can_compare_the_paths_by_their_bits() -> None:
    first = [record(1), record(2)]
    paths = {1: stored(PATH), 2: stored(PATH)}
    # The same values, one with a negative zero: equal by value, not by bits.
    signed = {1: stored(PATH), 2: stored(np.array([[-0.0, 0.0], [1.0, 0.0]]))}

    assert reproduction(first, first, paths, signed)["passed"]
    by_bits = reproduction(first, first, paths, signed, same=same_stored_bits)
    assert by_bits["paths_differ_without_a_cut"] == [2] and not by_bits["passed"]


def write_run(
    folder: Path, config: dict, *, commit: str, clean: bool = True, finished: bool = True
) -> Path:
    folder.mkdir(parents=True)
    (folder / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    state = "work tree clean" if clean else "work tree differs from the commit"
    (folder / "git_commit.txt").write_text(f"{commit}\n{state}\n", encoding="utf-8")
    if finished:
        (folder / "metrics.json").write_text("{}", encoding="utf-8")
    return folder


def test_run_traces_to_its_commit_config_seed_and_dataset(repo_root: Path, tmp_path: Path) -> None:
    head = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    runs = tmp_path / "runs"
    training = write_run(
        runs / "train", {"script": "train.py", "training": {"seed": 2}}, commit=head
    )
    (training / "dataset_version.txt").write_text(
        "abc123\n2026-12-06_0818_final\n", encoding="utf-8"
    )
    rrt = {"script": "evaluate.py", "method": "rrt_connect", "evaluation": {"planner_seed": 1}}
    learned = {
        "script": "evaluate.py",
        "method": "il_hybrid",
        "evaluation": {"planner_seed": 0},
        # evaluate.py names the model; only evaluate_model.py stores it as a mapping.
        "model": "s0",
        "planner": {"training_run": str(training)},
    }
    timed = {
        "script": "measure_inference.py",
        "candidate_seed": 7,
        "model": "s0",
        "training_run": str(training),
    }
    judged = {
        "script": "evaluate_model.py",
        "seed": 2,
        "training_run": "train",
        "dataset": {"content_hash": "def456"},
        "model": {"trained_on": {"content_hash": "abc123"}},
    }

    def traced(name: str, config: dict, **changes: object) -> dict:
        return trace_run(write_run(runs / name, config, commit=head, **changes), runs, repo_root)

    plain = traced("rrt", rrt)
    assert plain["traced"] and plain["problems"] == []
    assert (plain["seed"], plain["commit"]) == (1, head)
    model = traced("hybrid", learned)
    assert model["traced"] and (model["model_seed"], model["model_dataset_hash"]) == (2, "abc123")
    inference = traced("timed", timed)
    assert inference["traced"] and (inference["seed"], inference["model_seed"]) == (7, 2)
    judged_run = traced("judged", judged)
    assert judged_run["traced"] and judged_run["dataset_hash"] == "def456"
    # What does not trace, and why.
    assert "made from a modified work tree" in traced("dirty", rrt, clean=False)["problems"]
    assert "not finished: no metrics.json" in traced("unfinished", rrt, finished=False)["problems"]
    unknown = trace_run(write_run(runs / "unknown", rrt, commit="0" * 40), runs, repo_root)
    assert any("not in the history of HEAD" in problem for problem in unknown["problems"])
    no_hash = traced("no_hash", judged | {"dataset": {"content_hash": ""}})
    assert "the config names no dataset hash" in no_hash["problems"]
    no_seed = traced("no_seed", rrt | {"evaluation": {}})
    assert not no_seed["traced"]
    lost = traced("lost", learned | {"planner": {"training_run": str(runs / "missing")}})
    assert any("names no seed" in problem for problem in lost["problems"])
    other = traced("other", {"script": "survey_scenes.py"})
    assert "runs of survey_scenes.py are not traced by the report" in other["problems"]
    # The training run itself must name its dataset, be clean and be in the history.
    for name, version in (("empty", ""), ("missing", None)):
        model_run = write_run(runs / f"train_{name}", {"training": {"seed": 0}}, commit=head)
        if version is not None:
            (model_run / "dataset_version.txt").write_text(version, encoding="utf-8")
        uses = traced(f"uses_{name}", learned | {"planner": {"training_run": str(model_run)}})
        assert any("names no dataset" in problem for problem in uses["problems"]), name
    for name, training_config, changes in (
        ("dirty", {"seed": 0}, {"clean": False}),
        ("foreign", {"seed": 0}, {"commit": "0" * 40}),
        ("unfinished", {"seed": 0}, {"finished": False}),
        ("seedless", {"seed": None}, {}),
    ):
        model_run = write_run(
            runs / f"train_{name}",
            {"training": training_config},
            **({"commit": head} | changes),
        )
        (model_run / "dataset_version.txt").write_text("abc\n", encoding="utf-8")
        uses = traced(f"uses_{name}", learned | {"planner": {"training_run": str(model_run)}})
        assert not uses["traced"], name
    # A run of evaluate_model.py whose model was trained on another dataset.
    mismatch = traced("mismatch", judged | {"model": {"trained_on": {"content_hash": "zzz"}}})
    assert any("another dataset" in problem for problem in mismatch["problems"])


def test_named_runs_lists_every_run_of_the_shipped_report_once_in_its_order(
    repo_root: Path,
) -> None:
    report = load_config(repo_root / "configs" / "report" / "final.yaml", FinalReportConfig)

    names = named_runs(report)

    assert len(names) == len(set(names)) == 80
    assert names[: len(report.final_test.all())] == list(report.final_test.all())
    assert {name for pair in report.reproduction for name in (pair.first, pair.repeat)} <= set(
        names
    )
    assert names[-len(report.inference) :] == list(report.inference)
