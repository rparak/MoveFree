"""Tests of reading a training run back; a whole run is read in tests/integration/test_train.py."""

from __future__ import annotations

from pathlib import Path

import pytest

from movefree.learning import CHECKPOINTS, TrainedRunError, load_trained_run, recorded_rates


def test_rates_of_a_stored_model_are_read_from_its_own_record() -> None:
    rates = {"any_of_n_success": 0.5, "per_sample_success": 0.25, "class_coverage": 0.4}
    other = {"any_of_n_success": 0.3, "per_sample_success": 0.3, "class_coverage": 0.2}
    metrics = {
        # The selected epoch with its full validation, the last one with its rates.
        "selected": {"epoch": 60, "validation": rates | {"scenes": 100, "classes": {}}},
        "last_epoch": {"epoch": 300, "validation": other},
    }

    assert recorded_rates(metrics, "selected", 60) == rates
    assert recorded_rates(metrics, "last_epoch", 300) == other
    # The two stored models of a run, each with its file and its record.
    assert CHECKPOINTS == {
        "selected": ("checkpoint.pt", "selected"),
        "last": ("checkpoint_last.pt", "last_epoch"),
    }
    # A checkpoint of another epoch than its record is not the model that was recorded.
    with pytest.raises(TrainedRunError, match="epoch 300, the record 'selected' .* epoch 60"):
        recorded_rates(metrics, "selected", 300)
    with pytest.raises(TrainedRunError, match="epoch 60, the record 'last_epoch' .* epoch 300"):
        recorded_rates(metrics, "last_epoch", 60)


def test_folder_that_is_not_a_finished_training_run_is_refused(tmp_path: Path) -> None:
    unfinished = tmp_path / "unfinished"
    unfinished.mkdir()
    with pytest.raises(TrainedRunError, match="not a finished run: metrics.json is missing"):
        load_trained_run(unfinished)

    cases = {
        "analysis": ("script: analyze_model.py\ntraining: {}\nrobot: {}\ncollision: {}\n", "{}"),
        "no_collision": ("script: train.py\ntraining: {}\nrobot: {}\n", '{"selected": {}}'),
        "no_selected": ("script: train.py\ntraining: {}\nrobot: {}\ncollision: {}\n", "{}"),
        "empty": ("", '{"selected": {}}'),
        "a_list": ("script: train.py\ntraining: {}\nrobot: {}\ncollision: {}\n", "[]"),
    }
    for name, (config, metrics) in cases.items():
        run = tmp_path / name
        run.mkdir()
        (run / "config.yaml").write_text(config, encoding="utf-8")
        (run / "metrics.json").write_text(metrics, encoding="utf-8")
        with pytest.raises(TrainedRunError, match="is not a run of scripts/train.py"):
            load_trained_run(run)
    for name, (config, metrics) in {
        "broken_yaml": ("script: [train.py\n", '{"selected": {}}'),
        "broken_json": ("script: train.py\n", "{"),
    }.items():
        run = tmp_path / name
        run.mkdir()
        (run / "config.yaml").write_text(config, encoding="utf-8")
        (run / "metrics.json").write_text(metrics, encoding="utf-8")
        with pytest.raises(TrainedRunError, match="cannot read the run"):
            load_trained_run(run)


def test_run_stores_two_models_and_no_other(tmp_path: Path) -> None:
    with pytest.raises(TrainedRunError, match="stores the models selected, last, got 'best'"):
        load_trained_run(tmp_path, "best")
