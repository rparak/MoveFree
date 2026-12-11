"""The configs of the final training load and name their model and seed."""

from __future__ import annotations

from pathlib import Path

import pytest

from movefree.config import TrainingConfig, load_config

FINAL_CONFIGS = Path(__file__).resolve().parents[3] / "configs" / "training" / "final"


@pytest.mark.parametrize("path", sorted(FINAL_CONFIGS.glob("*.yaml")), ids=lambda path: path.stem)
def test_final_config_loads_with_the_model_and_seed_of_its_name(path: Path) -> None:
    config = load_config(path, TrainingConfig)

    model, *_, seed = path.stem.split("_")
    assert config.model == model
    assert seed == f"s{config.seed}"


def test_there_are_twelve_final_configs() -> None:
    assert len(list(FINAL_CONFIGS.glob("*.yaml"))) == 12
