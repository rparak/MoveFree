"""Tests of scripts/make_readme_assets.py on hand-made survey runs."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest
import yaml

TRAIN_COMMIT = "1" * 40
OOD_COMMIT = "2" * 40


@pytest.fixture(scope="module")
def script(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("make_readme_assets")


def survey_metrics(counts: dict[str, int], distinct: dict[str, int]) -> dict:
    total = sum(counts.values())
    shares = {label: {"count": count, "fraction": count / total} for label, count in counts.items()}
    # For scenes with several obstacles the two differ; the plots show the nearest one.
    every_obstacle = {label: {"count": 1, "fraction": 0.25} for label in counts}
    return {
        "passages": {"all_obstacles": every_obstacle, "nearest_obstacle": shares},
        "distinct_classes_per_scene": distinct,
    }


def write_run(runs_dir: Path, name: str, commit: str, metrics: dict | None) -> None:
    run_dir = runs_dir / name
    run_dir.mkdir(parents=True)
    (run_dir / "config.yaml").write_text("script: survey_scenes.py\n", encoding="utf-8")
    (run_dir / "git_commit.txt").write_text(f"{commit}\nwork tree clean\n", encoding="utf-8")
    if metrics is not None:
        (run_dir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")


@pytest.fixture
def arguments(tmp_path: Path, render_config_data: Callable[[], dict]) -> list[str]:
    """Arguments that point the script at runs, configs and assets under ``tmp_path``."""
    runs_dir = tmp_path / "runs"
    write_run(
        runs_dir,
        "2026-01-01_0000_survey_train",
        TRAIN_COMMIT,
        survey_metrics({"left": 30, "right": 40, "over": 20, "under": 10}, {"1": 4, "2": 16}),
    )
    write_run(
        runs_dir,
        "2026-01-01_0001_survey_ood",
        OOD_COMMIT,
        survey_metrics({"left": 5, "right": 5, "over": 8, "under": 2}, {"0": 1, "1": 2, "3": 1}),
    )
    config = tmp_path / "readme_assets.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "survey_plots": {
                    "train_run": "2026-01-01_0000_survey_train",
                    "ood_run": "2026-01-01_0001_survey_ood",
                }
            }
        ),
        encoding="utf-8",
    )
    render = tmp_path / "render.yaml"
    render.write_text(yaml.safe_dump(render_config_data()), encoding="utf-8")
    return [
        *("--config", str(config), "--render", str(render)),
        *("--runs-dir", str(runs_dir), "--assets-dir", str(tmp_path / "assets")),
    ]


def test_assets_are_made_from_the_runs_and_say_where_they_came_from(
    script: ModuleType, arguments: list[str], tmp_path: Path
) -> None:
    assert script.main(arguments) == 0

    assets_dir = tmp_path / "assets"
    assert sorted(path.name for path in assets_dir.iterdir()) == [
        "assets.json",
        "survey_distinct_classes.pdf",
        "survey_distinct_classes.png",
        "survey_passage_shares.pdf",
        "survey_passage_shares.png",
    ]
    recorded = json.loads((assets_dir / "assets.json").read_text(encoding="utf-8"))["assets"]
    runs = [
        {
            "run": "2026-01-01_0000_survey_train",
            "git_commit": TRAIN_COMMIT,
            "work_tree_modified": False,
        },
        {
            "run": "2026-01-01_0001_survey_ood",
            "git_commit": OOD_COMMIT,
            "work_tree_modified": False,
        },
    ]
    assert recorded["survey_passage_shares"] == {
        "files": ["survey_passage_shares.pdf", "survey_passage_shares.png"],
        "runs": runs,
        "data": {
            "Training scenes": {"left": 0.3, "right": 0.4, "over": 0.2, "under": 0.1},
            "OOD scenes": {"left": 0.25, "right": 0.25, "over": 0.4, "under": 0.1},
        },
    }
    assert recorded["survey_distinct_classes"]["runs"] == runs
    assert recorded["survey_distinct_classes"]["data"] == {
        "Training scenes": {"1": 4, "2": 16},
        "OOD scenes": {"0": 1, "1": 2, "3": 1},
    }


def test_regenerating_replaces_the_assets_with_the_same_files(
    script: ModuleType, arguments: list[str], tmp_path: Path
) -> None:
    assert script.main(arguments) == 0
    first = {path.name: path.read_bytes() for path in (tmp_path / "assets").iterdir()}

    assert script.main(arguments) == 0

    assert {path.name: path.read_bytes() for path in (tmp_path / "assets").iterdir()} == first


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        ("no_run", "is not a finished run: config.yaml is missing"),
        ("no_metrics", "is not a finished run: metrics.json is missing"),
        ("other_script", "is not a run of survey_scenes.py"),
        ("no_commit", "cannot read the git commit of the run"),
    ],
)
def test_run_that_is_not_a_finished_survey_gives_no_assets(
    script: ModuleType,
    arguments: list[str],
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    damage: str,
    message: str,
) -> None:
    run_dir = tmp_path / "runs" / "2026-01-01_0001_survey_ood"
    if damage == "no_run":
        for path in run_dir.iterdir():
            path.unlink()
        run_dir.rmdir()
    elif damage == "no_metrics":
        (run_dir / "metrics.json").unlink()
    elif damage == "other_script":
        (run_dir / "config.yaml").write_text("script: analyze_survey.py\n", encoding="utf-8")
    else:
        (run_dir / "git_commit.txt").unlink()

    assert script.main(arguments) == 1

    assert message in caplog.text
    assert not (tmp_path / "assets" / "assets.json").exists()


@pytest.mark.parametrize(
    ("metrics", "message"),
    [
        ({"distinct_classes_per_scene": {"1": 2}}, "KeyError: 'passages'"),
        ({"passages": {"nearest_obstacle": None}, "distinct_classes_per_scene": {}}, "TypeError"),
        (
            survey_metrics({"left": 1, "right": 1, "over": 1, "under": 1}, {"two": 4}),
            "ValueError",
        ),
        (survey_metrics({"left": 1, "right": 1, "over": 1}, {"1": 3}), "KeyError: 'under'"),
        ([], "TypeError"),
    ],
)
def test_metrics_that_are_not_those_of_a_survey_name_their_run(
    script: ModuleType,
    arguments: list[str],
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    metrics: object,
    message: str,
) -> None:
    run_dir = tmp_path / "runs" / "2026-01-01_0000_survey_train"
    (run_dir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")

    assert script.main(arguments) == 1

    assert "2026-01-01_0000_survey_train: metrics.json does not hold" in caplog.text
    assert message in caplog.text
    assert not (tmp_path / "assets").exists()


def test_number_that_cannot_be_recorded_leaves_the_existing_assets_alone(
    script: ModuleType, arguments: list[str], tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    assert script.main(arguments) == 0
    before = {path.name: path.read_bytes() for path in (tmp_path / "assets").iterdir()}
    damaged = survey_metrics({"left": 30, "right": 40, "over": 20, "under": 10}, {"1": 4})
    damaged["passages"]["nearest_obstacle"]["left"]["fraction"] = float("nan")
    (tmp_path / "runs" / "2026-01-01_0000_survey_train" / "metrics.json").write_text(
        json.dumps(damaged), encoding="utf-8"
    )

    assert script.main(arguments) == 1

    assert "error:" in caplog.text
    # Neither a figure nor the record was replaced.
    assert {path.name: path.read_bytes() for path in (tmp_path / "assets").iterdir()} == before
