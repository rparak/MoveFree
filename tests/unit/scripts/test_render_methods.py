"""Tests of scripts/render_methods.py on hand-made runs and scenes.

The frames themselves are drawn by ``movefree.viz.hero`` and
``movefree.viz.methods_animation``, which have their own tests; here the runs
are read and checked, the rule picks the scenes, and the frames and the still
image are put together into a run.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import yaml
from PIL import Image

from movefree.bench.stored import StoredQuery
from movefree.config import MethodsRenderConfig, load_config, to_data
from movefree.optim import PathSpline, Trajectory
from movefree.scenes import Obstacle, Scene
from movefree.viz.camera import CameraPose
from movefree.viz.hero import ViewScore, frame_configurations, frame_count, ghost_opacities

RRT, IL, HYBRID = "rrt_connect", "il", "il_hybrid"
CVAE_RUN = "runs/2026-01-01_cvae_s0"


@pytest.fixture(scope="module")
def script(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("render_methods")


@pytest.fixture(scope="module")
def shipped(repo_root: Path) -> MethodsRenderConfig:
    return load_config(
        repo_root / "configs" / "viz" / "methods_animation.yaml", MethodsRenderConfig
    )


def run_config(method: str, **changes: object) -> dict:
    """The stored config of an evaluation run, as far as the script reads it."""
    return {
        "script": "evaluate.py",
        "method": method,
        "robot": {"name": "ur5e"},
        "scenes": {"split": "final_test"},
        "collision": {"margin": 0.01},
        "evaluation": {"planner_seed": 0},
        "planner": {} if method == RRT else {"training_run": CVAE_RUN},
        "model": None if method == RRT else "s0",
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
    write_run(tmp_path, "il_run", run_config(IL), records)
    stored = {8: StoredQuery(None, None)}
    monkeypatch.setattr(script, "read_paths", lambda path: stored)

    run = script.read_method_run(tmp_path, "il_run", IL)

    assert sorted(run.records) == [8, 9]
    assert run.stored is stored
    assert run.solved(8) and not run.solved(9) and not run.solved(7)


@pytest.mark.parametrize(
    ("config", "records", "message"),
    [
        (run_config(IL, script="replay.py"), [], "not a run of evaluate.py"),
        (run_config(HYBRID), [], "a run of il_hybrid, not of il"),
        (run_config(IL), [{"scene_seed": 9, "success": True}], "have no stored path"),
    ],
)
def test_run_that_does_not_fit_is_refused(
    script: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    config: dict,
    records: list[dict],
    message: str,
) -> None:
    write_run(tmp_path, "il_run", config, records)
    monkeypatch.setattr(script, "read_paths", lambda path: {})
    with pytest.raises(script.MethodsError, match=message):
        script.read_method_run(tmp_path, "il_run", IL)


def method_run(
    script: ModuleType, method: str, records: dict | None = None, **changes: object
) -> object:
    return script.MethodRun(f"{method}_run", run_config(method, **changes), records or {}, {})


def method_sets(script: ModuleType, **changes: dict) -> dict:
    """Two sets of runs of the three methods; ``changes`` change one run of the second."""
    return {
        table: {
            method: method_run(
                script, method, **(changes.get(method, {}) if table == "ood" else {})
            )
            for method in (RRT, IL, HYBRID)
        }
        for table in ("final_test", "ood")
    }


def test_runs_with_one_robot_checker_model_and_seed_fit(script: ModuleType) -> None:
    script.check_runs(method_sets(script), 0, "s0")


@pytest.mark.parametrize(
    ("changes", "seed", "model", "message"),
    [
        ({IL: {"robot": {"name": "ur10e"}}}, 0, "s0", "robot"),
        ({HYBRID: {"collision": {"margin": 0.02}}}, 0, "s0", "collision"),
        (
            {HYBRID: {"planner": {"training_run": "runs/2026-01-01_cvae_s1"}}},
            0,
            "s0",
            "one model",
        ),
        ({IL: {"model": "s1"}}, 0, "s0", "uses the model s1, the rule s0"),
        ({}, 0, "s1", "uses the model s0, the rule s1"),
        ({RRT: {"evaluation": {"planner_seed": 1}}}, 0, "s0", "planner seed 1, the rule 0"),
        ({}, 1, "s0", "planner seed 0, the rule 1"),
    ],
)
def test_runs_that_differ_in_robot_checker_model_or_seed_are_refused(
    script: ModuleType, changes: dict, seed: int, model: str, message: str
) -> None:
    with pytest.raises(script.MethodsError, match=message):
        script.check_runs(method_sets(script, **changes), seed, model)


def solved(stage: str | None = None) -> dict:
    return {"success": True, "stage": stage, "planning_time": 0.02}


def failed(status: str = "no_free_candidate") -> dict:
    return {"success": False, "status": status, "planning_time": 0.01}


def rule_sets(script: ModuleType, test: dict, ood: dict) -> dict:
    """Sets as the rule reads them: per seed the records and passages of the methods.

    ``test`` maps a seed to the passage of every method that solved it (``None``
    for a failure); ``ood`` maps a seed to the records of the three methods.
    """

    def scenes(records: dict, passages: dict) -> SimpleNamespace:
        runs = {
            method: method_run(
                script, method, {seed: rows[method] for seed, rows in records.items()}
            )
            for method in (RRT, IL, HYBRID)
        }
        return SimpleNamespace(runs=runs, passages=lambda seed: passages[seed])

    records = {
        seed: {
            method: failed() if passage is None else solved("check")
            for method, passage in by_method.items()
        }
        for seed, by_method in test.items()
    }
    passages = {
        seed: {method: passage for method, passage in by_method.items() if passage is not None}
        for seed, by_method in test.items()
    }
    return {
        "final_test": scenes(records, passages),
        "ood_size_yaw": scenes(ood, dict.fromkeys(ood, {})),
    }


def every(passage: str) -> dict:
    return dict.fromkeys((RRT, IL, HYBRID), passage)


TEST = {
    # A failure of MoveFree-IL: not a scene that all three solved.
    3: {RRT: "left", IL: None, HYBRID: "left"},
    # Over for RRT-Connect and MoveFree-IL-Hybrid, but not solved by MoveFree-IL: it
    # would be the scene of level 1 if the rule took a scene not solved by all three.
    4: {RRT: "over", IL: None, HYBRID: "over"},
    5: every("right"),
    6: every("left"),
    7: {RRT: "over", IL: "right", HYBRID: "over"},
    8: every("left"),
    9: {RRT: "under", IL: "left", HYBRID: "right"},
}
OOD = {
    20: {RRT: solved(), IL: failed(), HYBRID: solved("fallback")},
    21: {RRT: failed("timeout"), IL: failed(), HYBRID: solved("repair")},
    # MoveFree-IL solved it: not the OOD scene, although the hybrid repaired.
    22: {RRT: solved(), IL: solved("check"), HYBRID: solved("repair")},
    23: {RRT: solved(), IL: failed(), HYBRID: solved("repair")},
    24: {RRT: solved(), IL: failed(), HYBRID: solved("repair")},
}


def test_rule_picks_the_lowest_seed_of_the_first_fitting_level_and_the_ood_scene(
    script: ModuleType, shipped: MethodsRenderConfig
) -> None:
    chosen = script.choose_scenes(shipped, rule_sets(script, TEST, OOD))

    # Left and right at the first level; over only for RRT-Connect and MoveFree-IL-Hybrid;
    # under only for RRT-Connect. The OOD scene: RRT-Connect solved, MoveFree-IL did not,
    # MoveFree-IL-Hybrid repaired.
    assert chosen == [(6, 0), (5, 0), (7, 1), (9, 2), (23, None)]


@pytest.mark.parametrize(
    ("test", "ood", "message"),
    [
        ({seed: TEST[seed] for seed in (5, 6, 7)}, OOD, "passes the box under at any level"),
        (TEST, {seed: OOD[seed] for seed in (20, 21, 22)}, "fits the rule of the OOD scene"),
    ],
)
def test_rule_that_finds_no_scene_is_refused(
    script: ModuleType, shipped: MethodsRenderConfig, test: dict, ood: dict, message: str
) -> None:
    with pytest.raises(script.MethodsError, match=message):
        script.choose_scenes(shipped, rule_sets(script, test, ood))


def straight(q_start: tuple, q_goal: tuple, duration: float) -> Trajectory:
    knots = np.array([q_start, q_goal], dtype=float)
    length = float(np.linalg.norm(knots[1] - knots[0]))
    spline = PathSpline(parameters=np.array([0.0, length]), knots=knots)
    speed = length / duration
    return Trajectory(spline, np.array([0.0, length]), np.array([speed, speed]))


BLOCK = Obstacle(position=(0.8, 0.1, 0.3), size=(0.05, 0.3, 0.3), yaw=0.0)
TOOL = np.linspace([0.5, -0.3, 0.4], [0.5, 0.3, 0.4], 5)


def clip_queries(
    shipped: MethodsRenderConfig,
) -> dict[str, dict[int, dict]]:
    """Per set, per scene seed of a clip: the scene and the query of every method.

    The final-test clips are solved by all three methods in their class; in the
    OOD clip MoveFree-IL finds no path and MoveFree-IL-Hybrid repairs one.
    """
    queries: dict[str, dict[int, dict]] = {"final_test": {}, "ood_size_yaw": {}}
    for index, clip in enumerate(shipped.clips):
        q_start, q_goal = (0.1 * index, 0.0, 0.0), (0.1 * index + 0.5, 0.2, 0.0)
        ood = clip.example == "ood_size_yaw"
        methods = {}
        for slot, method in enumerate((RRT, IL, HYBRID)):
            if ood and method == IL:
                methods[method] = {"record": failed(), "trajectory": None, "passage": None}
                continue
            stage = None if method == RRT else ("repair" if ood else "check")
            methods[method] = {
                "record": solved(stage) | {"planning_time": 0.1 * (slot + 1)},
                "trajectory": straight(q_start, q_goal, 0.1 + 0.05 * index + 0.05 * slot),
                "passage": clip.example,
            }
        queries["ood_size_yaw" if ood else "final_test"][clip.scene_seed] = {
            "scene": Scene(q_start=q_start, q_goal=q_goal, obstacles=(BLOCK,)),
            "methods": methods,
        }
    return queries


def fake_set_scenes(queries: dict[str, dict[int, dict]]) -> type:
    class Scenes:
        def __init__(self, runs: dict, root: Path) -> None:
            self.runs = runs
            self._queries = queries["ood_size_yaw" if "ood" in runs[RRT].name else "final_test"]

        def scene(self, seed: int) -> Scene:
            return self._queries[seed]["scene"]

        def tool(self, method: str, seed: int) -> np.ndarray:
            return TOOL + 0.01 * len(method)

        def passages(self, seed: int) -> dict[str, str]:
            methods = self._queries[seed]["methods"]
            return {m: q["passage"] for m, q in methods.items() if q["passage"] is not None}

    return Scenes


def fake_read(
    script: ModuleType, queries: dict[str, dict[int, dict]], robot: dict
) -> Callable[[Path, str, str], object]:
    def read(runs_dir: Path, name: str, method: str) -> object:
        table = "ood_size_yaw" if "ood" in name else "final_test"
        records, stored = {}, {}
        for seed, query in queries[table].items():
            entry = query["methods"][method]
            if entry["record"] is None:
                # This method's run has no query of the scene.
                continue
            records[seed] = entry["record"]
            if entry["trajectory"] is not None:
                stored[seed] = StoredQuery(None, entry["trajectory"])
        return script.MethodRun(name, run_config(method, robot=robot), records, stored)

    return read


class ClipRenderer:
    """Stands in for the renderer of a clip and records what it is asked to draw."""

    instances: list[ClipRenderer] = []

    def __init__(self, robot: object, scene: Scene, config: object, root: Path) -> None:
        self.scene = scene
        self.width, self.height = config.image.width, config.image.height
        self.ghost_opacity = config.palette.ghost_opacity
        self.views: list[tuple[float, float]] = []
        self.calls: list[tuple[tuple, tuple | None, float, int]] = []
        self.model = None
        ClipRenderer.instances.append(self)

    def __enter__(self) -> ClipRenderer:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def look_from(self, azimuth: float, elevation: float) -> None:
        self.views.append((azimuth, elevation))

    def frame(self, configurations: list, overlays: list) -> CameraPose:
        return CameraPose(lookat=(0.0, 0.0, 0.0), distance=2.0)

    def render(self, q: np.ndarray, ghost: np.ndarray | None = None, overlays: list = ()) -> object:
        ghost_q = None if ghost is None else tuple(ghost)
        self.calls.append((tuple(q), ghost_q, self.ghost_opacity, len(overlays)))
        return np.full((self.height, self.width, 3), int(40 + 100 * q[0]), dtype=np.uint8)


def small_config(tmp_path: Path, repo_root: Path, **changes: dict) -> Path:
    data = yaml.safe_load(
        (repo_root / "configs" / "viz" / "methods_animation.yaml").read_text("utf-8")
    )
    data["look"] |= {"panel_width": 40, "panel_height": 30, "font_size": 8, "row_height": 12}
    data["static"]["width"] = 86
    data["timing"]["end_hold"] = 0.2
    for key, value in changes.items():
        data[key] |= value
    config = tmp_path / "methods_animation.yaml"
    config.write_text(yaml.safe_dump(data), encoding="utf-8")
    return config


def render_main(
    script: ModuleType,
    tmp_path: Path,
    config: Path,
    monkeypatch: pytest.MonkeyPatch,
    robot: dict,
    queries: dict[str, dict[int, dict]],
) -> tuple[int, Path]:
    monkeypatch.setattr(script, "read_method_run", fake_read(script, queries, robot))
    monkeypatch.setattr(script, "SetScenes", fake_set_scenes(queries))
    ClipRenderer.instances = []
    monkeypatch.setattr(script, "HeroRenderer", ClipRenderer)
    monkeypatch.setattr(
        script,
        "score_clip",
        lambda renderer, scene, tools, pose, view, config: ViewScore(*view, 0.1, 0.0, 0.0),
    )
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    code = script.main(["--config", str(config), "--name", "methods", "--runs-dir", str(runs_dir)])
    return code, runs_dir


def test_clips_play_every_method_into_its_ghost_one_after_the_other_in_a_run(
    script: ModuleType,
    tmp_path: Path,
    repo_root: Path,
    shipped: MethodsRenderConfig,
    monkeypatch: pytest.MonkeyPatch,
    arm3_data: Callable[[], dict],
) -> None:
    queries = clip_queries(shipped)
    config = small_config(tmp_path, repo_root)

    code, runs_dir = render_main(script, tmp_path, config, monkeypatch, arm3_data(), queries)

    assert code == 0
    (run_dir,) = runs_dir.iterdir()
    timing = load_config(config, MethodsRenderConfig).timing
    clips = [query for table in ("final_test", "ood_size_yaw") for query in queries[table].values()]
    counts = [
        frame_count(
            [q["trajectory"].duration for q in clip["methods"].values() if q["trajectory"]],
            timing,
        )
        for clip in clips
    ]
    frames = sorted((run_dir / "frames").iterdir())
    assert [frame.name for frame in frames] == [f"frame_{i:04d}.png" for i in range(sum(counts))]
    # Two rows of text over three panels of 40 x 30 px with gaps of 4 px.
    assert np.asarray(Image.open(frames[0])).shape == (12 + 12 + 30, 128, 3)

    assert len(ClipRenderer.instances) == 6
    for renderer, clip, count in zip(ClipRenderer.instances, clips, counts, strict=True):
        goal, start = tuple(clip["scene"].q_goal), tuple(clip["scene"].q_start)
        expected = []
        for method in (RRT, IL, HYBRID):
            motion = clip["methods"][method]["trajectory"]
            if motion is None:
                # Without a path the robot stays at its start, with the ghost at the goal.
                expected.append([(start, 0.34)] * count)
            else:
                expected.append(
                    list(
                        zip(
                            map(tuple, frame_configurations(motion, count, timing)),
                            ghost_opacities(motion.duration, count, timing, 0.34),
                            strict=True,
                        )
                    )
                )
        # One drawing per change of a panel, the panels in turn, frame by frame.
        drawn, last = [], [None, None, None]
        for index in range(count):
            for slot in range(3):
                if expected[slot][index] != last[slot]:
                    drawn.append(expected[slot][index])
                    last[slot] = expected[slot][index]
        # Nothing is drawn but the frames: the still image takes the last one.
        assert [(q, opacity) for q, _, opacity, _ in renderer.calls] == drawn
        for _, ghost, opacity, _ in renderer.calls:
            assert ghost == (None if opacity == 0.0 else goal)
        assert len(renderer.views) == 1

    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert (metrics["frames"], metrics["frames_per_second"]) == (sum(counts), 20)
    assert (metrics["width"], metrics["height"]) == (128, 54)
    entries = metrics["clips"]
    assert [entry["scene_seed"] for entry in entries] == [c.scene_seed for c in shipped.clips]
    assert [entry["first_frame"] for entry in entries] == list(np.cumsum([0, *counts[:-1]]))
    assert [entry["frames"] for entry in entries] == counts
    assert [entry["level"] for entry in entries] == [0, 0, 0, 0, None, None]
    # The added scene, by its name and origin, before the OOD scene of the rule.
    added = entries[4]
    assert (added["example"], added["table"], added["scene_seed"]) == (
        "phase_5_animation",
        "final_test",
        121006,
    )
    assert added["origin"] == shipped.added_scenes[0].origin
    assert [entry["origin"] for entry in entries[:4] + entries[5:]] == [None] * 5
    ood = entries[-1]
    assert ood["hidden"] == pytest.approx(0.1)
    assert ood["elevation"] == pytest.approx(shipped.clips[-1].elevation)
    assert ood["methods"][IL]["label"] == r"MoveFree-IL $\cdot$ no path (no free candidate)"
    assert ood["methods"][IL]["duration"] is None
    assert ood["methods"][HYBRID]["label"] == r"MoveFree-IL-Hybrid $\cdot$ 300 ms $\cdot$ repaired"
    # The still image: the last frame of each of the six clips, scaled to the width of
    # its config.
    still = metrics["still"]
    assert still["file"] == "still.png"
    with Image.open(run_dir / "still.png") as image:
        assert (
            image.size
            == (still["width"], still["height"])
            == (86, round(86 * (6 * 54 + 5 * 4) / 128))
        )
    assert (run_dir / "still.png").stat().st_size == still["bytes"]


def test_config_whose_seed_the_rule_does_not_find_makes_no_run(
    script: ModuleType,
    tmp_path: Path,
    repo_root: Path,
    shipped: MethodsRenderConfig,
    monkeypatch: pytest.MonkeyPatch,
    arm3_data: Callable[[], dict],
    caplog: pytest.LogCaptureFixture,
) -> None:
    queries = clip_queries(shipped)
    # A lower seed that all three solved on the left comes first by the rule.
    queries["final_test"] = {121000: queries["final_test"][121007]} | queries["final_test"]

    code, runs_dir = render_main(
        script, tmp_path, small_config(tmp_path, repo_root), monkeypatch, arm3_data(), queries
    )

    assert code == 1
    assert "left: the rule finds scene 121000, the config names 121007" in caplog.text
    assert list(runs_dir.iterdir()) == []


@pytest.mark.parametrize("fault", ["no query", "no query of one method", "unsolved"])
def test_added_scene_that_the_runs_cannot_play_makes_no_run(  # noqa: PLR0913 - fixtures
    script: ModuleType,
    tmp_path: Path,
    repo_root: Path,
    shipped: MethodsRenderConfig,
    monkeypatch: pytest.MonkeyPatch,
    arm3_data: Callable[[], dict],
    caplog: pytest.LogCaptureFixture,
    fault: str,
) -> None:
    queries = clip_queries(shipped)
    added = queries["final_test"][121006]["methods"]
    if fault == "no query":
        del queries["final_test"][121006]
    elif fault == "no query of one method":
        added[IL] = {"record": None, "trajectory": None, "passage": None}
    else:
        added[RRT] = {"record": failed("timeout"), "trajectory": None, "passage": None}

    code, runs_dir = render_main(
        script, tmp_path, small_config(tmp_path, repo_root), monkeypatch, arm3_data(), queries
    )

    assert code == 1
    expected = {
        "no query": (
            "phase_5_animation: 2026-12-08_1220_final_test_rrt_connect_p0 has no query of scene "
            "121006"
        ),
        "no query of one method": (
            "phase_5_animation: 2026-12-08_1250_final_test_il_n16_s0 has no query of scene 121006"
        ),
        "unsolved": "phase_5_animation: RRT-Connect did not solve scene 121006",
    }[fault]
    assert expected in caplog.text
    assert list(runs_dir.iterdir()) == []


def test_added_scene_that_the_rule_also_chooses_makes_no_run(  # noqa: PLR0913 - fixtures
    script: ModuleType,
    tmp_path: Path,
    repo_root: Path,
    shipped: MethodsRenderConfig,
    monkeypatch: pytest.MonkeyPatch,
    arm3_data: Callable[[], dict],
    caplog: pytest.LogCaptureFixture,
) -> None:
    queries = clip_queries(shipped)
    # Scene 121006, the added one, is the lowest that all three pass on the left, so the
    # rule chooses it for the first clip as well.
    for query in queries["final_test"][121006]["methods"].values():
        query["passage"] = "left"
    config = small_config(tmp_path, repo_root)
    data = yaml.safe_load(config.read_text(encoding="utf-8"))
    data["clips"][0]["scene_seed"] = 121006
    config.write_text(yaml.safe_dump(data), encoding="utf-8")

    code, runs_dir = render_main(script, tmp_path, config, monkeypatch, arm3_data(), queries)

    assert code == 1
    assert "a scene would play twice" in caplog.text
    assert list(runs_dir.iterdir()) == []


@pytest.mark.parametrize("end", ["start", "goal"])
def test_trajectory_that_does_not_run_from_the_start_to_the_goal_makes_no_run(
    script: ModuleType,
    tmp_path: Path,
    repo_root: Path,
    shipped: MethodsRenderConfig,
    monkeypatch: pytest.MonkeyPatch,
    arm3_data: Callable[[], dict],
    caplog: pytest.LogCaptureFixture,
    end: str,
) -> None:
    queries = clip_queries(shipped)
    clip = queries["final_test"][121010]
    scene = clip["scene"]
    moved = tuple(value + 1e-6 for value in (scene.q_start if end == "start" else scene.q_goal))
    clip["scene"] = Scene(
        q_start=moved if end == "start" else scene.q_start,
        q_goal=moved if end == "goal" else scene.q_goal,
        obstacles=scene.obstacles,
    )

    code, runs_dir = render_main(
        script, tmp_path, small_config(tmp_path, repo_root), monkeypatch, arm3_data(), queries
    )

    assert code == 1
    assert "does not run from the start to the goal" in caplog.text
    assert list(runs_dir.iterdir()) == []


def test_still_image_over_its_limit_leaves_its_run_unfinished(
    script: ModuleType,
    tmp_path: Path,
    repo_root: Path,
    shipped: MethodsRenderConfig,
    monkeypatch: pytest.MonkeyPatch,
    arm3_data: Callable[[], dict],
    caplog: pytest.LogCaptureFixture,
) -> None:
    config = small_config(tmp_path, repo_root, static={"max_kilobytes": 0.01})

    code, runs_dir = render_main(
        script, tmp_path, config, monkeypatch, arm3_data(), clip_queries(shipped)
    )

    assert code == 1
    assert "of its limit" in caplog.text
    (run_dir,) = runs_dir.iterdir()
    assert not (run_dir / "metrics.json").exists()


def test_config_that_is_not_valid_makes_no_run(script: ModuleType, tmp_path: Path) -> None:
    config = tmp_path / "methods.yaml"
    config.write_text("sets: []\n", encoding="utf-8")
    assert script.main(["--config", str(config), "--name", "x", "--runs-dir", str(tmp_path)]) == 1
    assert list(tmp_path.iterdir()) == [config]


def test_scene_with_another_number_of_obstacles_than_one_is_refused(
    script: ModuleType,
    arm3_data: Callable[[], dict],
    arm3_scenes: Callable[[], dict],
    collision_config: object,
    fixtures_root: Path,
) -> None:
    config = run_config(
        RRT, robot=arm3_data(), scenes=arm3_scenes(), collision=to_data(collision_config)
    )
    scenes = script.SetScenes({RRT: script.MethodRun("rrt", config, {}, {})}, fixtures_root)
    scenes.generator = SimpleNamespace(
        generate=lambda seed: Scene(q_start=(0, 0, 0), q_goal=(1, 0, 0), obstacles=(BLOCK, BLOCK))
    )
    with pytest.raises(script.MethodsError, match="scene 4 has 2 obstacles, not one"):
        scenes.scene(4)


def test_query_whose_path_the_judge_rejected_makes_no_run(
    script: ModuleType,
    tmp_path: Path,
    repo_root: Path,
    shipped: MethodsRenderConfig,
    monkeypatch: pytest.MonkeyPatch,
    arm3_data: Callable[[], dict],
    caplog: pytest.LogCaptureFixture,
) -> None:
    queries = clip_queries(shipped)
    # In the OOD clip MoveFree-IL returned a path, but the judge did not accept it.
    (ood,) = queries["ood_size_yaw"].values()
    ood["methods"][IL]["record"] = {"success": False, "status": "success", "planning_time": 0.01}

    code, runs_dir = render_main(
        script, tmp_path, small_config(tmp_path, repo_root), monkeypatch, arm3_data(), queries
    )

    assert code == 1
    assert "the judge did not accept" in caplog.text
    assert list(runs_dir.iterdir()) == []
