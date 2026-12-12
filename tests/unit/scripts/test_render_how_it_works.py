"""Tests of scripts/render_how_it_works.py on hand-made runs and scenes.

The images themselves are drawn by ``movefree.viz.how_it_works``, which has its
own tests; here the runs are read and checked, and the rule picks its scene.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
import yaml

from movefree.config import FourPanelImage, SceneRuleLevel
from movefree.scenes import Obstacle, Scene
from movefree.viz.how_it_works import StartFacts

MSE_RUN = "2026-01-01_0000_final_test_il_n1_mse_s0"
IL_RUN = "2026-01-01_0001_final_test_il_n16_s0"
HYBRID_RUN = "2026-01-01_0002_final_test_il_hybrid_n16_s0"
CVAE_RUN = "runs/2026-01-01_cvae_s0"


@pytest.fixture(scope="module")
def script(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("render_how_it_works")


def run_config(method: str, **changes: object) -> dict:
    """The stored config of an evaluation run, as far as the script reads it."""
    return {
        "script": "evaluate.py",
        "method": method,
        "robot": {"name": "ur5e"},
        "scenes": {"split": "final_test"},
        "collision": {"margin": 0.01},
        "evaluation": {"planner_seed": 0},
        "planner": {
            "training_run": CVAE_RUN,
            "candidates": 1 if method == "il" else 16,
            "torch_threads": 1,
        },
        **changes,
    }


def write_run(runs_dir: Path, name: str, config: dict, records: list[dict]) -> None:
    run_dir = runs_dir / name
    run_dir.mkdir(parents=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    lines = [json.dumps(record) for record in records]
    (run_dir / "queries.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_stored_run_is_read_without_its_warm_up(script: ModuleType, tmp_path: Path) -> None:
    records = [
        {"scene_seed": 7, "warmup": True, "success": True},
        {"scene_seed": 8, "warmup": False, "success": True},
        {"scene_seed": 9, "success": False},
    ]
    write_run(tmp_path, IL_RUN, run_config("il"), records)

    run = script.read_stored_run(tmp_path, IL_RUN, "il")

    assert run.name == IL_RUN
    assert sorted(run.records) == [8, 9]
    assert run.config["method"] == "il"
    with pytest.raises(script.HowItWorksError, match="not a run of evaluate.py of il_hybrid"):
        script.read_stored_run(tmp_path, IL_RUN, "il_hybrid")


def three_runs(script: ModuleType, **changes: dict) -> tuple:
    """The MSE, IL and hybrid runs of two scenes, each with changes to its config."""
    records = {1: {"success": True}, 2: {"success": True}}
    return tuple(
        script.StoredRun(name, run_config(method, **changes.get(key, {})), dict(records))
        for key, name, method in (
            ("mse", MSE_RUN, "il"),
            ("il", IL_RUN, "il"),
            ("hybrid", HYBRID_RUN, "il_hybrid"),
        )
    )


def test_runs_that_measured_the_same_scenes_with_one_model_fit(script: ModuleType) -> None:
    # The MSE run has a model of its own; the hybrid may run on other threads, since its
    # paths are read, not drawn again.
    mse, il, hybrid = three_runs(
        script,
        mse={"planner": {"training_run": "runs/mse", "candidates": 1, "torch_threads": 1}},
        hybrid={"planner": {"training_run": "runs/2026-01-01_cvae_s0", "torch_threads": 4}},
    )
    script.check_runs(mse, il, hybrid)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"hybrid": {"robot": {"name": "ur10e"}}}, "robot"),
        ({"il": {"scenes": {"split": "ood_place"}}}, "scenes"),
        ({"mse": {"collision": {"margin": 0.02}}}, "collision"),
        ({"hybrid": {"evaluation": {"planner_seed": 1}}}, "planner seeds"),
        ({"hybrid": {"planner": {"training_run": "runs/cvae_s1"}}}, "different models"),
        (
            {"mse": {"planner": {"training_run": "m", "candidates": 16, "torch_threads": 1}}},
            "draws 16 paths, not one",
        ),
        (
            {"il": {"planner": {"training_run": CVAE_RUN, "candidates": 16, "torch_threads": 2}}},
            r"thread counts \[1, 2\]",
        ),
    ],
)
def test_runs_that_do_not_fit_are_refused(script: ModuleType, changes: dict, message: str) -> None:
    with pytest.raises(script.HowItWorksError, match=message):
        script.check_runs(*three_runs(script, **changes))


def test_runs_of_other_scenes_are_refused(script: ModuleType) -> None:
    mse, il, hybrid = three_runs(script)
    del hybrid.records[2]
    with pytest.raises(script.HowItWorksError, match="same scenes"):
        script.check_runs(mse, il, hybrid)


@pytest.mark.parametrize(
    ("mse_status", "il_success", "hybrid", "fits"),
    [
        ("no_free_candidate", True, {"success": True, "stage": "check"}, True),
        # The MSE path was free, or failed for another reason.
        ("success", True, {"success": True, "stage": "check"}, False),
        ("timeout", True, {"success": True, "stage": "check"}, False),
        ("no_free_candidate", False, {"success": True, "stage": "check"}, False),
        # The hybrid repaired or fell back: the image would not show what it did.
        ("no_free_candidate", True, {"success": True, "stage": "repair"}, False),
        ("no_free_candidate", True, {"success": False, "stage": "fallback"}, False),
    ],
)
def test_stored_outcome_of_a_scene_must_be_the_one_the_image_shows(
    script: ModuleType, mse_status: str, il_success: bool, hybrid: dict, fits: bool
) -> None:
    mse, il, hybrid_run = three_runs(script)
    mse.records[1] = {"status": mse_status, "success": mse_status == "success"}
    il.records[1] = {"success": il_success}
    hybrid_run.records[1] = hybrid

    assert script.stored_outcome(mse, il, hybrid_run, 1) is fits


class FakePaths:
    """What the paths of every scene give the rule, without drawing them again."""

    def __init__(self, found: dict[int, dict[str, Any]]) -> None:
        self.found = found
        self.asked: list[int] = []

    def of(self, seed: int, scene: object) -> dict[str, Any]:
        self.asked.append(seed)
        return self.found[seed]


def level(**conditions: object) -> SceneRuleLevel:
    return SceneRuleLevel(
        **{
            "start_height_max": None,
            "start_tool_angle_max": None,
            "opposite_sides": False,
            "box_bottom": None,
            "chosen_passage": None,
            **conditions,
        }
    )


def rule_image(*levels: SceneRuleLevel) -> FourPanelImage:
    return FourPanelImage(
        name="how_it_works_test",
        scene_seed=0,
        levels=levels,
        azimuth_offset=0.0,
        elevation=-0.5,
        see_through_start=False,
    )


def facts(height: float) -> StartFacts:
    return StartFacts(height=height, tool_angle=0.5, opposite_sides=True, box_bottom=0.1)


SEEDS = [10, 11, 12, 13, 14]
# The scenes themselves are not looked at: the fake paths know what the rule asks.
SCENES = dict.fromkeys(SEEDS)
FACTS = {10: facts(0.5), 11: facts(0.2), 12: facts(0.2), 13: facts(0.2), 14: facts(0.5)}
# Scene 11 does not fit the stored outcome; 12 has a free MSE path; 13 meets every
# condition and passes under; 14 is high but passes over.
OUTCOME = {10: True, 11: False, 12: True, 13: True, 14: True}
FOUND = {
    10: {"mse_through_box": True, "classes": ["left", "over"], "chosen_passage": "over"},
    12: {"mse_through_box": False, "classes": ["left", "over"], "chosen_passage": "over"},
    13: {"mse_through_box": True, "classes": ["over", "under"], "chosen_passage": "under"},
    14: {"mse_through_box": True, "classes": ["over", "right"], "chosen_passage": "over"},
}


def test_rule_takes_the_lowest_seed_of_the_strictest_level_that_finds_one(
    script: ModuleType,
) -> None:
    image = rule_image(
        level(start_height_max=0.3, chosen_passage="over"),
        level(start_height_max=0.3),
        level(),
    )
    paths = FakePaths(FOUND)

    seed, found_at, counts = script.choose_scene(image, SEEDS, SCENES, FACTS, OUTCOME, paths)

    # The first level finds nothing: its one low scene that fits passes under.
    assert (seed, found_at) == (13, 1)
    assert counts == [
        {
            "start_and_box": 3,
            "stored_outcome": 2,
            "mse_through_box": 1,
            "two_classes": 1,
            "chosen_passage": 0,
        },
        {
            "start_and_box": 3,
            "stored_outcome": 2,
            "mse_through_box": 1,
            "two_classes": 1,
            "chosen_passage": 1,
        },
    ]
    # The paths are drawn again only for scenes that passed the cheaper conditions.
    assert set(paths.asked) == {12, 13}


def test_rule_needs_candidates_in_two_classes(script: ModuleType) -> None:
    found = {**FOUND, 10: {**FOUND[10], "classes": ["left"]}}
    seed, _, counts = script.choose_scene(
        rule_image(level()), SEEDS, SCENES, FACTS, OUTCOME, FakePaths(found)
    )
    assert seed == 13
    assert counts[0]["mse_through_box"] == 3
    assert counts[0]["two_classes"] == 2


def test_rule_that_finds_no_scene_at_any_level_makes_no_image(script: ModuleType) -> None:
    image = rule_image(
        level(start_height_max=0.1), level(chosen_passage="under", start_height_max=0.1)
    )
    with pytest.raises(script.HowItWorksError, match="how_it_works_test: no scene meets any level"):
        script.choose_scene(image, SEEDS, SCENES, FACTS, OUTCOME, FakePaths(FOUND))


def test_runs_that_cannot_be_read_make_no_run(script: ModuleType, tmp_path: Path) -> None:
    config = tmp_path / "how_it_works.yaml"
    data = yaml.safe_load(
        (Path(script.REPO_ROOT) / "configs" / "viz" / "how_it_works.yaml").read_text(
            encoding="utf-8"
        )
    )
    config.write_text(yaml.safe_dump(data), encoding="utf-8")
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()

    code = script.main(
        ["--config", str(config), "--name", "how_it_works", "--runs-dir", str(runs_dir)]
    )

    assert code == 1
    assert list(runs_dir.iterdir()) == []


def test_config_that_is_not_valid_makes_no_run(script: ModuleType, tmp_path: Path) -> None:
    config = tmp_path / "how_it_works.yaml"
    config.write_text("mse_run: final_test\n", encoding="utf-8")
    assert script.main(["--config", str(config), "--name", "x", "--runs-dir", str(tmp_path)]) == 1
    assert list(tmp_path.iterdir()) == [config]


BOX = Obstacle(position=(0.0, 0.0, 0.5), size=(0.1, 0.1, 0.1), yaw=0.0)
SCENE = Scene(q_start=(0.0,) * 6, q_goal=(1.0,) * 6, obstacles=(BOX,))
# The class of the tool along candidate k, which passes the box at x = k + 1.
LABELS = ["left", "right", "over", "under", "left"]


class FakePlanner:
    """Draws fixed candidates, shortest first, and records the seed of the query."""

    def __init__(self, paths: list[np.ndarray]) -> None:
        self.paths = paths
        self.seeds: list[int] = []

    def _sampled(self, q_start: object, q_goal: object, scene: Scene, seed: int) -> list:
        self.seeds.append(seed)
        return [path.copy() for path in self.paths]

    def prepare(self, scene: Scene) -> SimpleNamespace:
        return SimpleNamespace(checker="checker")


def candidate(index: int, dtype: type = np.float64) -> np.ndarray:
    """A path whose waypoints all hold its index."""
    return np.full((3, 6), float(index), dtype=dtype)


@pytest.fixture
def scene_paths(script: ModuleType, monkeypatch: pytest.MonkeyPatch) -> Callable[..., Any]:
    """Paths of a scene drawn by fake planners, with the given free candidates.

    The tool along candidate k lies at x = k + 1, outside the box, unless k is
    one that goes through the box; the MSE path is candidate 9, through the box.
    """

    def make(
        free: set[int],
        through: frozenset[int] = frozenset(),
        mse_free: bool = False,
        stored: dict[str, np.ndarray] | None = None,
    ) -> Any:  # noqa: ANN401 - the class of the script, loaded by path
        def tool(planner: object, scene: Scene, path: np.ndarray) -> np.ndarray:
            index = int(path[0, 0])
            x = 0.0 if index in through or index == 9 else index + 1.0
            return np.array([[x, 0.0, 0.5], [x, 0.0, 0.5]])

        def is_free(path: np.ndarray, checker: object) -> bool:
            index = int(path[0, 0])
            return mse_free if index == 9 else index in free

        def homotopy(tool: np.ndarray, obstacles: object) -> tuple:
            return (SimpleNamespace(value=LABELS[int(tool[0, 0]) - 1]),)

        monkeypatch.setattr(script, "candidate_is_free", is_free)
        monkeypatch.setattr(script, "homotopy_class", homotopy)
        paths = object.__new__(script.ScenePaths)
        paths._planners = {
            "mse": FakePlanner([candidate(9)]),
            "cvae": FakePlanner([candidate(index) for index in range(5)]),
        }
        chosen = min(free) if free else 0
        given = stored or {}
        paths._stored = {
            method: {7: SimpleNamespace(path=given.get(method, candidate(chosen)))}
            for method in ("il", "il_hybrid")
        }
        paths._seed = 3
        paths._known = {}
        paths._tool = tool
        return paths

    return make


def test_chosen_candidate_is_the_first_free_one_and_the_stored_path(
    scene_paths: Callable[..., Any],
) -> None:
    paths = scene_paths(free={2, 3})

    found = paths.of(7, SCENE)

    drawn = found["paths"]
    assert drawn.chosen == 2
    assert len(drawn.candidates) == 5
    # The candidates and the MSE path are drawn with the seed of the query.
    assert [planner.seeds for planner in paths._planners.values()] == [[3], [3]]
    assert found["mse_through_box"]
    assert drawn.mse_inside.all()
    assert found["chosen_passage"] == "over"
    assert found["free_candidates"] == 2
    # Computed once per scene.
    assert paths.of(7, SCENE) is found
    assert paths._planners["cvae"].seeds == [3]


def test_candidates_through_the_box_have_no_class(scene_paths: Callable[..., Any]) -> None:
    # Candidates 0 and 4 pass left, 1 goes through the box: one class only.
    found = scene_paths(free={0}, through=frozenset({1, 2, 3})).of(7, SCENE)
    assert found["classes"] == ["left"]
    assert found["chosen_passage"] == "left"
    every = scene_paths(free={0}).of(7, SCENE)
    assert every["classes"] == ["left", "over", "right", "under"]


@pytest.mark.parametrize("method", ["il", "il_hybrid"])
def test_chosen_candidate_that_is_not_the_stored_path_makes_no_image(
    script: ModuleType, scene_paths: Callable[..., Any], method: str
) -> None:
    paths = scene_paths(free={2, 3}, stored={method: candidate(3)})
    with pytest.raises(script.HowItWorksError, match=f"not the stored path of {method}$"):
        paths.of(7, SCENE)


def test_stored_path_of_another_precision_is_not_the_chosen_candidate(
    script: ModuleType, scene_paths: Callable[..., Any]
) -> None:
    paths = scene_paths(free={2}, stored={"il": candidate(2, np.float32)})
    with pytest.raises(script.HowItWorksError, match="not the stored path of il$"):
        paths.of(7, SCENE)


def test_free_mse_path_or_no_free_candidate_makes_no_image(
    script: ModuleType, scene_paths: Callable[..., Any]
) -> None:
    with pytest.raises(script.HowItWorksError, match="MSE path drawn again is free"):
        scene_paths(free={2}, mse_free=True).of(7, SCENE)
    with pytest.raises(script.HowItWorksError, match="no candidate drawn again is free"):
        scene_paths(free=set()).of(7, SCENE)
