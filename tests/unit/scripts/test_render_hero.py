"""Tests of scripts/render_hero.py on hand-made runs and scenes.

The frames themselves are drawn by ``movefree.viz.hero``, which has its own
tests; here the runs are read and checked, and the rule picks the scene of a panel.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import yaml
from PIL import Image

from movefree.bench.homotopy import tool_path
from movefree.bench.stored import StoredQuery
from movefree.config import HeroPanel, RobotConfig, from_dict, to_data
from movefree.optim import PathSpline, Trajectory
from movefree.robots import RobotModel
from movefree.scenes import Obstacle, Scene, build_scene_model
from movefree.viz.hero import ViewScore, frame_configurations, frame_count, ghost_opacities

RUN = "2026-01-01_0002_final_test_il_hybrid_n16_s0"
OOD_RUN = "2026-01-01_0003_final_ood_place_il_hybrid_n16_s0"
CVAE_RUN = "runs/2026-01-01_cvae_s0"


@pytest.fixture(scope="module")
def script(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("render_hero")


def run_config(**changes: object) -> dict:
    """The stored config of an evaluation run, as far as the script reads it."""
    return {
        "script": "evaluate.py",
        "method": "il_hybrid",
        "robot": {"name": "ur5e"},
        "scenes": {"split": "final_test"},
        "collision": {"margin": 0.01},
        "evaluation": {"planner_seed": 0},
        "planner": {"training_run": CVAE_RUN},
        **changes,
    }


def write_run(runs_dir: Path, name: str, config: dict, records: list[dict]) -> None:
    run_dir = runs_dir / name
    run_dir.mkdir(parents=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    lines = [json.dumps(record) for record in records]
    (run_dir / "queries.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_run_is_read_without_its_warm_up_with_its_stored_paths(
    script: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    records = [
        {"scene_seed": 7, "warmup": True, "success": True},
        {"scene_seed": 8, "warmup": False, "success": True},
        {"scene_seed": 9, "success": False},
    ]
    write_run(tmp_path, RUN, run_config(), records)
    stored = {8: StoredQuery(None, None)}
    read = []
    monkeypatch.setattr(script, "read_paths", lambda path: read.append(path) or stored)

    run = script.read_hybrid_run(tmp_path, RUN)

    assert run.name == RUN
    assert sorted(run.records) == [8, 9]
    assert run.stored is stored
    assert read == [tmp_path / RUN / "paths.npz"]


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"script": "replay.py"}, "not a run of evaluate.py"),
        ({"method": "il"}, "a run of il, not of il_hybrid"),
    ],
)
def test_run_of_another_script_or_method_is_refused(
    script: ModuleType, tmp_path: Path, changes: dict, message: str
) -> None:
    write_run(tmp_path, RUN, run_config(**changes), [])
    with pytest.raises(script.HeroError, match=message):
        script.read_hybrid_run(tmp_path, RUN)


def hybrid_run(script: ModuleType, name: str, **changes: object) -> object:
    return script.HybridRun(name, run_config(**changes), {}, {})


def test_runs_of_other_scene_sets_with_one_robot_checker_model_and_seed_fit(
    script: ModuleType,
) -> None:
    ood = hybrid_run(script, OOD_RUN, scenes={"split": "ood_place"})
    script.check_runs([hybrid_run(script, RUN), ood])


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"robot": {"name": "ur10e"}}, "robot"),
        ({"collision": {"margin": 0.02}}, "collision"),
        ({"planner": {"training_run": "runs/2026-01-01_cvae_s1"}}, "another model"),
        ({"evaluation": {"planner_seed": 1}}, "another planner seed"),
    ],
)
def test_runs_that_differ_in_robot_checker_model_or_seed_are_refused(
    script: ModuleType, changes: dict, message: str
) -> None:
    with pytest.raises(script.HeroError, match=message):
        script.check_runs([hybrid_run(script, RUN), hybrid_run(script, OOD_RUN, **changes)])


def fake_scenes(records: dict[int, dict], passages: dict[int, str]) -> SimpleNamespace:
    asked = []

    def passage(seed: int) -> str:
        asked.append(seed)
        return passages[seed]

    return SimpleNamespace(run=SimpleNamespace(records=records), passage=passage, asked=asked)


def solved(stage: str, *, valid: bool = True) -> dict:
    return {"success": True, "trajectory_valid": valid, "stage": stage}


RECORDS = {
    10: solved("repair"),
    11: solved("check"),
    12: {"success": False, "trajectory_valid": None, "stage": "check"},
    13: solved("check"),
    14: solved("fallback"),
    9: solved("check"),
    # Solved, but its stored trajectory failed its checks.
    8: solved("check", valid=False),
    15: solved("repair", valid=False),
}
PASSAGES = {
    8: "right",
    9: "over",
    11: "left",
    12: "right",
    13: "right",
    10: "under",
    14: "left",
    15: "over",
}


@pytest.mark.parametrize(
    ("stage", "passage", "seed"),
    [
        # The lowest seed at the stage, whatever its label.
        ("check", None, 9),
        ("repair", None, 10),
        ("fallback", None, 14),
        # The lowest seed at the stage with the label; 12 failed, 8 has no valid trajectory.
        ("check", "right", 13),
        ("check", "left", 11),
    ],
)
def test_rule_picks_the_lowest_seed_that_ended_at_the_stage_with_the_label(
    script: ModuleType, stage: str, passage: str | None, seed: int
) -> None:
    panel = HeroPanel(set="final_test", stage=stage, passage=passage, scene_seed=seed)
    scenes = fake_scenes(RECORDS, PASSAGES)

    assert script.choose_scene(panel, scenes) == seed
    # The label is asked only of the solved queries at the stage with a valid trajectory.
    assert set(scenes.asked) <= {9, 11, 13}
    if passage is None:
        assert scenes.asked == []


def test_rule_that_finds_no_scene_is_refused(script: ModuleType) -> None:
    panel = HeroPanel(set="final_test", stage="repair", passage="over", scene_seed=10)
    with pytest.raises(script.HeroError, match="no scene of final_test ended at repair with over"):
        script.choose_scene(panel, fake_scenes(RECORDS, PASSAGES))


def straight(q_start: tuple, q_goal: tuple, duration: float) -> Trajectory:
    knots = np.array([q_start, q_goal], dtype=float)
    length = float(np.linalg.norm(knots[1] - knots[0]))
    spline = PathSpline(parameters=np.array([0.0, length]), knots=knots)
    speed = length / duration
    return Trajectory(spline, np.array([0.0, length]), np.array([speed, speed]))


def test_tool_path_runs_along_the_stored_trajectory_and_has_its_label(
    script: ModuleType,
    arm3_data: Callable[[], dict],
    arm3_scenes: Callable[[], dict],
    collision_config: object,
    fixtures_root: Path,
) -> None:
    q_start, q_goal = (-0.6, 0.0, 0.0), (0.6, 0.0, 0.0)
    config = run_config(
        robot=arm3_data(), scenes=arm3_scenes(), collision=to_data(collision_config)
    )
    stored = {5: StoredQuery(np.array([q_start, q_goal]), straight(q_start, q_goal, 1.0))}
    scenes = script.SetScenes(script.HybridRun(RUN, config, {}, stored), fixtures_root)
    # The tip moves at 0.5 m height; a low block below it: the path passes over it.
    block = Obstacle(position=(0.95, 0.0, 0.2), size=(0.1, 0.3, 0.2), yaw=math.pi / 2)
    scenes.generator = SimpleNamespace(
        generate=lambda seed: Scene(q_start=q_start, q_goal=q_goal, obstacles=(block,))
    )

    tool = scenes.tool(5)

    robot = from_dict(RobotConfig, arm3_data())
    model = build_scene_model(robot, [], fixtures_root)
    binding = RobotModel.from_model(model, robot)
    ends = tool_path(model, binding, np.array([q_start, q_goal]))
    np.testing.assert_allclose(tool[[0, -1]], ends, atol=1e-9)
    assert len(tool) > 2
    assert scenes.passage(5) == "over"


def write_config(tmp_path: Path, repo_root: Path, **panel: object) -> Path:
    data = yaml.safe_load((repo_root / "configs" / "viz" / "hero.yaml").read_text("utf-8"))
    data["panels"] = [data["panels"][0] | panel, *data["panels"][1:]]
    config = tmp_path / "hero.yaml"
    config.write_text(yaml.safe_dump(data), encoding="utf-8")
    return config


class FakeSetScenes:
    """The scenes of a set, every query solved at the check with the label left."""

    trajectory: Trajectory | None = None

    def __init__(self, run: object, root: Path) -> None:
        self.run = SimpleNamespace(
            records={seed: solved("check") for seed in range(121000, 141000)},
            stored={},
        )

    def passage(self, seed: int) -> str:
        return "left"


def fake_runs(script: ModuleType, monkeypatch: pytest.MonkeyPatch, robot: dict) -> None:
    monkeypatch.setattr(
        script, "read_hybrid_run", lambda runs_dir, name: hybrid_run(script, name, robot=robot)
    )
    monkeypatch.setattr(script, "SetScenes", FakeSetScenes)


def test_config_whose_seed_the_rule_does_not_find_makes_no_run(
    script: ModuleType,
    tmp_path: Path,
    repo_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    arm3_data: Callable[[], dict],
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake_runs(script, monkeypatch, arm3_data())
    # The rule finds 121000, the lowest seed of the fake set.
    config = write_config(tmp_path, repo_root)
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()

    code = script.main(["--config", str(config), "--name", "hero", "--runs-dir", str(runs_dir)])

    assert code == 1
    assert "the rule finds scene 121000, the config names 121006" in caplog.text
    assert list(runs_dir.iterdir()) == []


def test_runs_that_do_not_fit_make_no_run(
    script: ModuleType, tmp_path: Path, repo_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def read(runs_dir: Path, name: str) -> object:
        seed = 1 if "ood_place" in name else 0
        return hybrid_run(script, name, evaluation={"planner_seed": seed})

    monkeypatch.setattr(script, "read_hybrid_run", read)
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    config = repo_root / "configs" / "viz" / "hero.yaml"

    code = script.main(["--config", str(config), "--name", "hero", "--runs-dir", str(runs_dir)])

    assert code == 1
    assert list(runs_dir.iterdir()) == []


def test_config_that_is_not_valid_makes_no_run(script: ModuleType, tmp_path: Path) -> None:
    config = tmp_path / "hero.yaml"
    config.write_text("sets: []\n", encoding="utf-8")
    assert script.main(["--config", str(config), "--name", "x", "--runs-dir", str(tmp_path)]) == 1
    assert list(tmp_path.iterdir()) == [config]


class PanelRenderer:
    """Stands in for the renderer of one panel and records what it is asked to draw."""

    def __init__(self, size: int) -> None:
        self.size = size
        self.ghost_opacity = 0.34
        self.calls: list[tuple[tuple, tuple | None, float]] = []

    def __enter__(self) -> PanelRenderer:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def render(self, q: np.ndarray, ghost: np.ndarray | None = None, overlays: list = ()) -> object:
        self.calls.append((tuple(q), None if ghost is None else tuple(ghost), self.ghost_opacity))
        return np.full((self.size, self.size, 3), int(40 + 100 * q[0]), dtype=np.uint8)


def hero_scenes(repo_root: Path) -> dict[str, dict]:
    """For every set of the shipped config, solved queries at the seeds of its panels."""
    data = yaml.safe_load((repo_root / "configs" / "viz" / "hero.yaml").read_text("utf-8"))
    sets: dict[str, dict] = {entry["run"]: {} for entry in data["sets"]}
    keys = {entry["key"]: entry["run"] for entry in data["sets"]}
    for index, panel in enumerate(data["panels"]):
        q_start, q_goal = (0.1 * index, 0.0, 0.0), (0.1 * index + 0.5, 0.2, 0.0)
        sets[keys[panel["set"]]][panel["scene_seed"]] = {
            "record": solved(panel["stage"]) | {"planning_time": 0.01 * (index + 1)},
            "passage": panel["passage"] or "left",
            "trajectory": straight(q_start, q_goal, 0.1 + 0.05 * index),
            "scene": Scene(q_start=q_start, q_goal=q_goal, obstacles=(BLOCK,)),
        }
    return sets


BLOCK = Obstacle(position=(0.8, 0.1, 0.3), size=(0.05, 0.3, 0.3), yaw=0.0)


def fake_set_scenes(sets: dict[str, dict]) -> type:
    class Scenes:
        def __init__(self, run: object, root: Path) -> None:
            queries = sets[run.name]
            self.run = SimpleNamespace(
                records={seed: query["record"] for seed, query in queries.items()},
                stored={
                    seed: StoredQuery(None, query["trajectory"]) for seed, query in queries.items()
                },
            )
            self.generator = SimpleNamespace(generate=lambda seed: queries[seed]["scene"])
            self._queries = queries

        def passage(self, seed: int) -> str:
            return self._queries[seed]["passage"]

        def tool(self, seed: int) -> np.ndarray:
            return np.linspace([0.5, -0.3, 0.4], [0.5, 0.3, 0.4], 5)

    return Scenes


def render_main(
    script: ModuleType,
    tmp_path: Path,
    repo_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    robot: dict,
    sets: dict[str, dict],
) -> tuple[int, Path, list[PanelRenderer]]:
    monkeypatch.setattr(
        script, "read_hybrid_run", lambda runs_dir, name: hybrid_run(script, name, robot=robot)
    )
    monkeypatch.setattr(script, "SetScenes", fake_set_scenes(sets))
    renderers: list[PanelRenderer] = []

    def open_renderers(
        robot: object, heroes: list, render: object, look: object, root: Path
    ) -> list:
        renderers.extend(PanelRenderer(look.panel_size) for _ in heroes)
        return renderers

    monkeypatch.setattr(script, "open_renderers", open_renderers)
    monkeypatch.setattr(
        script,
        "choose_view",
        lambda renderer, hero, side, views, look: (
            ViewScore(side, -0.5, 0.0, 0.0, 0.0),
            [ViewScore(side, -0.5, 0.0, 0.0, 0.0)],
        ),
    )
    data = yaml.safe_load((repo_root / "configs" / "viz" / "hero.yaml").read_text("utf-8"))
    data["look"]["panel_size"] = 8
    data["timing"]["end_hold"] = 0.2
    config = tmp_path / "hero.yaml"
    config.write_text(yaml.safe_dump(data), encoding="utf-8")
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    code = script.main(["--config", str(config), "--name", "hero", "--runs-dir", str(runs_dir)])
    return code, runs_dir, renderers


def test_frames_play_every_panel_into_its_fading_ghost_and_are_stored_in_a_run(
    script: ModuleType,
    tmp_path: Path,
    repo_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    arm3_data: Callable[[], dict],
) -> None:
    sets = hero_scenes(repo_root)
    code, runs_dir, renderers = render_main(
        script, tmp_path, repo_root, monkeypatch, arm3_data(), sets
    )

    assert code == 0
    (run_dir,) = runs_dir.iterdir()
    queries = [query for queries in sets.values() for query in queries.values()]
    trajectories = [query["trajectory"] for query in queries]
    timing = script.load_config(tmp_path / "hero.yaml", script.HeroConfig).timing
    count = frame_count([motion.duration for motion in trajectories], timing)
    frames = sorted((run_dir / "frames").iterdir())
    assert [frame.name for frame in frames] == [f"frame_{i:04d}.png" for i in range(count)]
    last = np.asarray(Image.open(frames[-1]))
    np.testing.assert_array_equal(np.asarray(Image.open(run_dir / "last_frame.png")), last)
    # Three panels of 8 px with gaps of 4 px.
    assert last.shape == (32, 32, 3)

    assert len(renderers) == 9
    for renderer, query in zip(renderers, queries, strict=True):
        motion = query["trajectory"]
        goal = tuple(query["scene"].q_goal)
        expected = list(
            zip(
                map(tuple, frame_configurations(motion, count, timing)),
                ghost_opacities(motion.duration, count, timing, 0.34),
                strict=True,
            )
        )
        # One drawing per change of the configuration or of the ghost.
        distinct = [pair for i, pair in enumerate(expected) if i == 0 or pair != expected[i - 1]]
        assert [(q, opacity) for q, _, opacity in renderer.calls] == distinct
        for _, ghost, opacity in renderer.calls:
            assert ghost == (None if opacity == 0.0 else goal)
        # The ghost fades and is gone before the end; the robot ends at its goal.
        assert renderer.calls[0][2] == pytest.approx(0.34)
        assert renderer.calls[-1][1:] == (None, 0.0)
        assert renderer.calls[-1][0] == goal

    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert (metrics["frames"], metrics["frames_per_second"]) == (count, 20)
    assert (metrics["width"], metrics["height"]) == (32, 32)
    seeds = [seed for queries in sets.values() for seed in queries]
    assert [panel["scene_seed"] for panel in metrics["panels"]] == seeds
    first = metrics["panels"][0]
    assert first["stage"] == "check" and first["passage"] == "left"
    assert first["planning_time"] == pytest.approx(0.01)
    assert first["duration"] == pytest.approx(0.1)
    assert set(first) >= {"azimuth", "elevation", "hidden", "over_box", "robot_hidden", "views"}


@pytest.mark.parametrize("end", ["start", "goal"])
def test_trajectory_that_does_not_run_from_the_start_to_the_goal_makes_no_run(
    script: ModuleType,
    tmp_path: Path,
    repo_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    arm3_data: Callable[[], dict],
    caplog: pytest.LogCaptureFixture,
    end: str,
) -> None:
    sets = hero_scenes(repo_root)
    query = next(iter(next(iter(sets.values())).values()))
    scene = query["scene"]
    moved = tuple(value + 1e-6 for value in (scene.q_start if end == "start" else scene.q_goal))
    query["scene"] = Scene(
        q_start=moved if end == "start" else scene.q_start,
        q_goal=moved if end == "goal" else scene.q_goal,
        obstacles=scene.obstacles,
    )

    code, runs_dir, _ = render_main(script, tmp_path, repo_root, monkeypatch, arm3_data(), sets)

    assert code == 1
    assert "does not run from the start to the goal" in caplog.text
    assert list(runs_dir.iterdir()) == []
