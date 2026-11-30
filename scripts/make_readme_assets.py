"""Regenerates every figure of the README from stored runs.

Which runs the assets are made from is listed in ``configs/viz/readme_assets.yaml``.
The assets are written to ``docs/assets/`` and are committed; existing ones are
replaced. ``docs/assets/assets.json`` records for every asset the runs it came
from, the git commit each of those runs was made with, and the numbers that
the asset shows.

Assets today:

* ``survey_passage_shares``: the shares of the homotopy classes among the
  paths of the training and the OOD scene survey;
* ``survey_distinct_classes``: the number of scenes whose paths fall into 0,
  1, 2, ... different classes, for the same two surveys.

Each figure is written as a vector file (PDF) and as a PNG image, in the plot
style of the project (``movefree.viz.plots``). ``--usetex`` sets the text with
a real LaTeX installation; by default none is needed.

Usage:
    python scripts/make_readme_assets.py
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import yaml

from movefree.bench.homotopy import Passage
from movefree.bench.runs import CONFIG_FILE, METRICS_FILE, RunError, stored_git_state
from movefree.config import ConfigError, ReadmeAssetsConfig, RenderConfig, load_config
from movefree.viz.plots import (
    PlotStyleError,
    figure_files,
    plot_distinct_classes,
    plot_passage_shares,
    plot_style,
    save_figure,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = REPO_ROOT / "configs"
RUNS_DIR = REPO_ROOT / "runs"
ASSETS_DIR = REPO_ROOT / "docs" / "assets"
ASSETS_CONFIG = Path("viz") / "readme_assets.yaml"
RENDER_CONFIG = Path("viz") / "render.yaml"
PROVENANCE_FILE = "assets.json"
SURVEY_SCRIPT = "survey_scenes.py"
PASSAGE_SHARES = "survey_passage_shares"
DISTINCT_CLASSES = "survey_distinct_classes"
TRAIN_TITLE = "Training scenes"
OOD_TITLE = "OOD scenes"

logger = logging.getLogger("make_readme_assets")


class AssetError(RuntimeError):
    """Raised when an asset cannot be made from its runs."""


def read_survey(runs_dir: Path, name: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Reads the metrics of a finished scene survey and where it came from.

    Args:
        runs_dir: Directory of all runs.
        name: Name of the run folder.

    Returns:
        The metrics of the survey, and its provenance: the name of the run,
        the git commit it was made with and whether the work tree differed
        from that commit.

    Raises:
        AssetError: If the run is missing, is not a finished scene survey, or
            does not say which code made it.
    """
    run_dir = runs_dir / name
    try:
        config = yaml.safe_load((run_dir / CONFIG_FILE).read_text(encoding="utf-8"))
        metrics = json.loads((run_dir / METRICS_FILE).read_text(encoding="utf-8"))
        code = stored_git_state(run_dir)
    except FileNotFoundError as err:
        raise AssetError(
            f"{run_dir} is not a finished run: {Path(err.filename).name} is missing"
        ) from err
    except (OSError, RunError, ValueError, yaml.YAMLError) as err:
        raise AssetError(f"cannot read the run {run_dir}: {err}") from err
    if not isinstance(config, dict) or config.get("script") != SURVEY_SCRIPT:
        raise AssetError(f"{run_dir} is not a run of {SURVEY_SCRIPT}")
    provenance = {
        "run": name,
        "git_commit": code.commit,
        "work_tree_modified": code.modified,
    }
    return metrics, provenance


def survey_data(run: str, metrics: dict[str, Any]) -> tuple[dict[Passage, float], dict[int, int]]:
    """Takes from the metrics of a scene survey what the survey plots show.

    Args:
        run: Name of the run, for error messages.
        metrics: Metrics of the survey.

    Returns:
        The share of every homotopy class among the paths, as fractions for
        the obstacle of the scene, and the number of scenes per number of
        different classes among their paths.

    Raises:
        AssetError: If the metrics do not hold these numbers.
    """
    try:
        fractions = metrics["passages"]["nearest_obstacle"]
        shares = {passage: float(fractions[passage.value]["fraction"]) for passage in Passage}
        classes = {
            int(number): int(count)
            for number, count in metrics["distinct_classes_per_scene"].items()
        }
    except (AttributeError, KeyError, TypeError, ValueError) as err:
        raise AssetError(
            f"{run}: {METRICS_FILE} does not hold the passages and the distinct classes of "
            f"a scene survey ({type(err).__name__}: {err})"
        ) from err
    return shares, classes


def _parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--config",
        type=Path,
        default=CONFIGS_DIR / ASSETS_CONFIG,
        help=f"runs the assets are made from (default: configs/{ASSETS_CONFIG})",
    )
    parser.add_argument(
        "--render",
        type=Path,
        default=CONFIGS_DIR / RENDER_CONFIG,
        help=f"render config with the palette (default: configs/{RENDER_CONFIG})",
    )
    parser.add_argument(
        "--runs-dir", type=Path, default=RUNS_DIR, help="directory of all runs (default: runs/)"
    )
    parser.add_argument(
        "--assets-dir",
        type=Path,
        default=ASSETS_DIR,
        help="directory the assets are written to (default: docs/assets/)",
    )
    parser.add_argument("--usetex", action="store_true", help="set text with a LaTeX installation")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Regenerates the assets.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code: 0 on success, 1 on failure.
    """
    args = _parse_arguments(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        assets = load_config(args.config, ReadmeAssetsConfig)
        palette = load_config(args.render, RenderConfig).palette
        shares, classes, sources = [], [], []
        for title, run in (
            (TRAIN_TITLE, assets.survey_plots.train_run),
            (OOD_TITLE, assets.survey_plots.ood_run),
        ):
            metrics, provenance = read_survey(args.runs_dir, run)
            run_shares, run_classes = survey_data(run, metrics)
            shares.append((title, run_shares))
            classes.append((title, run_classes))
            sources.append(provenance)
        shown = {
            PASSAGE_SHARES: {
                title: {passage.value: share for passage, share in values.items()}
                for title, values in shares
            },
            DISTINCT_CLASSES: {
                title: {str(number): values[number] for number in sorted(values)}
                for title, values in classes
            },
        }
        # The record of the assets first: if it cannot be written, no figure is replaced.
        record = {
            "assets": {
                stem: {
                    "files": [file.name for file in figure_files(args.assets_dir / stem)],
                    "runs": sources,
                    "data": data,
                }
                for stem, data in shown.items()
            }
        }
        record_text = json.dumps(record, indent=2, allow_nan=False) + "\n"
        args.assets_dir.mkdir(parents=True, exist_ok=True)
        with plot_style(usetex=args.usetex):
            for stem, figure in (
                (PASSAGE_SHARES, plot_passage_shares(shares, palette)),
                (DISTINCT_CLASSES, plot_distinct_classes(classes, palette)),
            ):
                files = save_figure(figure, args.assets_dir / stem)
                logger.info("wrote %s", ", ".join(str(file) for file in files))
        provenance_file = args.assets_dir / PROVENANCE_FILE
        provenance_file.write_text(record_text, encoding="utf-8")
    # A number that JSON cannot hold (NaN) is a ValueError.
    except (AssetError, ConfigError, OSError, PlotStyleError, ValueError) as err:
        logger.error("error: %s", err)
        return 1
    logger.info("wrote %s", provenance_file)
    return 0


if __name__ == "__main__":
    sys.exit(main())
