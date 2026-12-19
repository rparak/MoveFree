"""The configs of the final training are the configs that the stored runs resolved.

Each file of ``configs/training/final/`` reproduces one model of the published
results with ``scripts/train.py``. A training run stores the training config it
resolved, so a stored run says what its config must be. A run that is not on
disk is skipped: the runs are not part of the repository, and a fresh clone has
them only from the release assets.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from movefree.config import TrainingConfig, load_config, to_data

REPO_ROOT = Path(__file__).resolve().parents[2]
FINAL_CONFIGS = REPO_ROOT / "configs" / "training" / "final"
RUNS_DIR = REPO_ROOT / "runs"

STORED_RUNS = {
    "cvae_s0": "2026-12-06_1632_final_cvae_s0_base_s0",
    "cvae_s1": "2026-12-06_1711_final_cvae_s1_base_s1",
    "cvae_s2": "2026-12-06_1751_final_cvae_s2_base_s2",
    "mse_s0": "2026-12-06_1830_final_mse_s0_base_s0",
    "mse_s1": "2026-12-06_1906_final_mse_s1_base_s1",
    "mse_s2": "2026-12-06_1941_final_mse_s2_base_s2",
    "cvae_scenes5000_s0": "2026-12-11_0343_final_cvae_scenes5000_s0_base_s0",
    "cvae_scenes5000_s1": "2026-12-11_0416_final_cvae_scenes5000_s1_base_s1",
    "cvae_scenes5000_s2": "2026-12-11_0449_final_cvae_scenes5000_s2_base_s2",
    "cvae_scenes10000_s0": "2026-12-11_0612_final_cvae_scenes10000_s0_base_s0",
    "cvae_scenes10000_s1": "2026-12-11_0648_final_cvae_scenes10000_s1_base_s1",
    "cvae_scenes10000_s2": "2026-12-11_0723_final_cvae_scenes10000_s2_base_s2",
}


def test_every_final_config_has_a_stored_run() -> None:
    assert sorted(path.stem for path in FINAL_CONFIGS.glob("*.yaml")) == sorted(STORED_RUNS)


@pytest.mark.stored_runs
@pytest.mark.parametrize("name", sorted(STORED_RUNS))
def test_final_config_is_the_resolved_config_of_its_run(name: str) -> None:
    run_config = RUNS_DIR / STORED_RUNS[name] / "config.yaml"
    if not run_config.is_file():
        pytest.skip(f"the run {STORED_RUNS[name]} is not on disk")
    stored = yaml.safe_load(run_config.read_text(encoding="utf-8"))

    config = load_config(FINAL_CONFIGS / f"{name}.yaml", TrainingConfig)

    assert stored["script"] == "train.py"
    assert to_data(config) == stored["training"]
