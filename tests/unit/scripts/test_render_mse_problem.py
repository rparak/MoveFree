"""Tests of the parts of scripts/render_mse_problem.py that need no stored run and draw nothing."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from movefree.bench.homotopy import tool_path
from movefree.config import CollisionConfig, RenderConfig, RobotConfig, from_dict
from movefree.learning import (
    PASSAGE_NAMES,
    AnalysisError,
    BlockedPath,
    SampleDeviation,
    TrainedRunError,
    TrainingData,
    base_position_of,
    diagnose_path,
    rebuild_scene,
)

EVALUATION = CollisionConfig(max_joint_step=0.01, safety_margin=0.01, clearance_cutoff=1.0)
DOF = 3


@pytest.fixture(scope="module")
def script(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("render_mse_problem")


def blocked_path(data: TrainingData, arm3: RobotConfig, root: Path) -> BlockedPath:
    """The straight motion of the first training scene in which it has a link through the box."""
    paths = data.train.paths
    for x, scene_seed in zip(paths.inputs, paths.scene_seeds, strict=True):
        scene = rebuild_scene(x, base_position_of(arm3, root), arm3, EVALUATION, root)
        path = np.linspace(x[:DOF], x[DOF : 2 * DOF], paths.targets.shape[1])
        diagnosis = diagnose_path(path, scene)
        if diagnosis.link_through_obstacle:
            dense = scene.checker.path_configurations(path)
            through = np.array(
                [q for q in dense if scene.checker.clearances(q).link_through_obstacle]
            )
            return BlockedPath(int(scene_seed), scene, path, "left", ("left",), diagnosis, through)
    raise AssertionError("no scene of the fixture has a straight motion through its box")


def test_expert_paths_of_a_scene_are_drawn_one_per_named_class(
    script: ModuleType, arm3_training_data: TrainingData
) -> None:
    paths = arm3_training_data.train.paths
    names = [[PASSAGE_NAMES[code] for code in row if code >= 0] for row in paths.passages]
    # One path per class and scene, as the selection of a training gives them: the first.
    keep = [
        row
        for row in range(len(names))
        if (int(paths.scene_seeds[row]), names[row])
        not in [(int(paths.scene_seeds[other]), names[other]) for other in range(row)]
    ]
    selected = dataclasses.replace(
        paths,
        inputs=paths.inputs[keep],
        targets=paths.targets[keep],
        passages=paths.passages[keep],
        scene_seeds=paths.scene_seeds[keep],
        planner_seeds=paths.planner_seeds[keep],
    )
    by_scene: dict[int, list[str]] = {}
    for row in keep:
        by_scene.setdefault(int(paths.scene_seeds[row]), []).append(names[row][0])
    scene_seed, classes = next(item for item in by_scene.items() if len(item[1]) >= 2)

    drawn = script.expert_paths_of(selected, scene_seed, tuple(reversed(classes)))

    # In the order asked for, each with the planner seed and the waypoints of its path.
    assert [name for name, _, _ in drawn] == list(reversed(classes))
    for name, planner_seed, path in drawn:
        (row,) = (
            row for row in keep if paths.scene_seeds[row] == scene_seed and names[row] == [name]
        )
        assert planner_seed == paths.planner_seeds[row]
        assert np.array_equal(path, paths.targets[row])
    # A class that the expert did not find in the scene, and all paths instead of one per class.
    missing = next(name for name in PASSAGE_NAMES if name not in classes)
    with pytest.raises(AnalysisError, match=f"class '{missing}' .* found 0"):
        script.expert_paths_of(selected, scene_seed, (missing,))
    repeated = next(
        (int(paths.scene_seeds[row]), names[row][0]) for row in range(len(names)) if row not in keep
    )
    with pytest.raises(AnalysisError, match="expected one selected expert path"):
        script.expert_paths_of(paths, repeated[0], (repeated[1],))


def test_robot_in_the_box_is_drawn_at_the_middle_sample_with_a_link_through_it(
    script: ModuleType, arm3_training_data: TrainingData, arm3: RobotConfig, fixtures_root: Path
) -> None:
    blocked = blocked_path(arm3_training_data, arm3, fixtures_root)

    q = script.collision_configuration(blocked)

    count = len(blocked.through)
    assert np.array_equal(q, blocked.through[(count - 1) // 2])
    assert blocked.scene.checker.clearances(q).link_through_obstacle
    # Of two samples the earlier one, of three the middle one.
    for kept, index in ((1, 0), (2, 0), (3, 1)):
        fewer = dataclasses.replace(blocked, through=blocked.through[:kept])
        assert np.array_equal(script.collision_configuration(fewer), blocked.through[index])


def test_lines_of_the_picture_are_the_expert_in_class_colours_and_the_model_on_top(
    script: ModuleType,
    arm3_training_data: TrainingData,
    arm3: RobotConfig,
    fixtures_root: Path,
    render_config_data: Callable[[], dict],
) -> None:
    render = from_dict(RenderConfig, render_config_data())
    blocked = blocked_path(arm3_training_data, arm3, fixtures_root)
    paths = arm3_training_data.train.paths
    rows = np.flatnonzero(paths.scene_seeds == blocked.scene_seed)[:2]
    expert = [("left", 0, paths.targets[rows[0]]), ("right", 1, paths.targets[rows[1]])]

    left, right, model = script.scene_overlays(blocked, expert, render)

    assert (left.color, right.color) == ("#338ced", "#e76624")
    assert left.direction is None and len(left.waypoints) == 0
    # The path of the model: the path colour, a marker per waypoint, the marks of its direction.
    assert model.color == render.palette.path
    assert model.direction is not None
    scene = blocked.scene
    assert np.allclose(model.waypoints, tool_path(scene.model, scene.robot, blocked.path))
    # Every line is sampled as the checker samples the path, from its start to its goal.
    dense = scene.checker.path_configurations(paths.targets[rows[0]])
    assert np.allclose(left.tool_positions, tool_path(scene.model, scene.robot, dense))
    assert np.allclose(model.tool_positions[0], model.waypoints[0])
    assert np.allclose(model.tool_positions[-1], model.waypoints[-1])


def test_colours_of_the_picture_are_named_and_points_below_the_expert_are_counted(
    script: ModuleType, render_config_data: Callable[[], dict]
) -> None:
    render = from_dict(RenderConfig, render_config_data())
    path = np.zeros((2, DOF))

    legend = script.legend_of([("left", 0, path), ("under", 3, path)], render)

    assert legend["path of the expert, left"] == "#338ced"
    assert legend["path of the expert, under"] == "#d28e05"
    assert legend["path of the model"] == render.palette.path
    assert legend["box"] == render.palette.obstacle
    assert not any("right" in name for name in legend)

    def sample(deviation: float, expert_mean: float) -> SampleDeviation:
        return SampleDeviation(0, False, deviation, expert_mean, 0.1, 2.0, 1)

    # Strictly below the mean of the expert: a path on the diagonal is not below it.
    assert script.below_the_expert([sample(0.2, 0.5), sample(0.5, 0.5), sample(0.7, 0.5)]) == 1
    assert script.below_the_expert([]) == 0


def test_what_is_not_a_training_run_is_refused_without_a_folder(
    script: ModuleType, tmp_path: Path
) -> None:
    run = tmp_path / "survey"
    run.mkdir()
    (run / "config.yaml").write_text("script: survey_scenes.py\n", encoding="utf-8")
    (run / "metrics.json").write_text("{}", encoding="utf-8")

    for folder in (run, tmp_path / "missing"):
        code = script.main(
            ["--run", str(folder), "--name", "picture", "--runs-dir", str(tmp_path / "runs")]
        )
        assert code == 1
    assert not (tmp_path / "runs").exists()


def test_run_is_read_with_the_repository_as_the_root_of_its_robot(
    script: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = []

    def refuse(run: Path, which: str, root: Path | None = None) -> None:
        seen.append(root)
        raise TrainedRunError("stop here")

    monkeypatch.setattr(script, "load_trained_run", refuse)

    code = script.main(["--run", str(tmp_path), "--name", "picture", "--runs-dir", str(tmp_path)])

    # The model of a tool_frame run is built again from its robot, relative to the repository.
    assert code == 1
    assert seen == [script.REPO_ROOT]
