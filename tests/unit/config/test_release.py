"""Tests of the release config schema and of the shipped release config."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import yaml

from movefree.config import (
    ASSET_NAMES,
    ConfigError,
    FinalReportConfig,
    ReleaseConfig,
    from_dict,
    load_config,
)

RELEASE = {
    "version": "1.0.0",
    "download_url": "https://example.org/releases/download/v1.0.0",
    "report_config": "configs/report/final.yaml",
    "report_run": "2026-12-11_1224_final_report",
    "figures_run": "2026-12-13_1211_results_figures",
    "path_quality_run": "2026-12-13_0812_path_quality",
    "models": ["2026-12-06_1632_final_cvae_s0_base_s0"],
    "left_out": ["checkpoint_last.pt"],
    "assets": {name: {"file": f"movefree-{name}.zip", "sha256": None} for name in ASSET_NAMES},
}


def test_a_release_config_loads_and_stores_what_it_names() -> None:
    config = from_dict(ReleaseConfig, RELEASE)

    assert config.models == ("2026-12-06_1632_final_cvae_s0_base_s0",)
    assert config.assets.models.sha256 is None
    assert config.assets.paths.file == "movefree-paths.zip"


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"version": "1.0"}, "MAJOR.MINOR.PATCH"),
        ({"download_url": "http://example.org/releases/download/v1.0.0"}, "https"),
        ({"download_url": "https://example.org/releases/download/v1.0.1"}, "/v1.0.0"),
        ({"report_config": "/abs/final.yaml"}, "relative YAML"),
        ({"report_run": "final_report"}, "run folder"),
        ({"models": []}, "at least one"),
        ({"models": [RELEASE["models"][0]] * 2}, "none twice"),
        ({"figures_run": RELEASE["report_run"]}, "named twice"),
        ({"left_out": ["../checkpoint.pt"]}, "file names"),
        ({"left_out": [".."]}, "file names"),
        ({"report_config": "../final.yaml"}, "relative YAML"),
    ],
)
def test_a_release_config_is_refused_where_it_cannot_hold(
    changes: dict[str, object], message: str
) -> None:
    with pytest.raises(ConfigError, match=message):
        from_dict(ReleaseConfig, RELEASE | changes)


@pytest.mark.parametrize(
    ("asset", "message"),
    [
        ({"file": "Models.ZIP"}, "lower-case .zip"),
        ({"file": "models.tar"}, "lower-case .zip"),
        ({"file": "movefree-models.zip", "sha256": "ABC"}, "64 lower-case hex"),
    ],
)
def test_an_archive_is_a_zip_with_a_pinned_hex_digest(
    asset: dict[str, object], message: str
) -> None:
    data = copy.deepcopy(RELEASE)
    data["assets"]["models"] = asset
    with pytest.raises(ConfigError, match=message):
        from_dict(ReleaseConfig, data)


def test_two_archives_cannot_share_a_file_name() -> None:
    data = copy.deepcopy(RELEASE)
    data["assets"]["runs"]["file"] = data["assets"]["models"]["file"]
    with pytest.raises(ConfigError, match="one file name"):
        from_dict(ReleaseConfig, data)


def test_shipped_release_names_the_final_models_of_the_report(repo_root: Path) -> None:
    config = load_config(repo_root / "configs" / "release" / "v1.0.0.yaml", ReleaseConfig)
    report = load_config(repo_root / config.report_config, FinalReportConfig)
    final_test = yaml.safe_load(
        (repo_root / "configs" / report.roles.final_test).read_text(encoding="utf-8")
    )

    assert config.download_url == "https://github.com/rparak/MoveFree/releases/download/v1.0.0"
    assert config.left_out == ("checkpoint_last.pt",)
    # The models are the training runs of the CVAE and MSE models of the roles of the
    # report, by the model table of the final test set.
    runs = {model["name"]: model["training_run"] for model in final_test["models"]}
    named = {*report.roles.models, *report.roles.mse_models}
    assert {f"runs/{run}" for run in config.models} == {runs[name] for name in named}
    for asset in ASSET_NAMES:
        assert getattr(config.assets, asset).file == f"movefree-v{config.version}-{asset}.zip"
        # Packed and pinned: a download is always checked.
        assert getattr(config.assets, asset).sha256 is not None
