"""Benchmarks one method on one set of scenes.

The command line of ``movefree.bench.evaluation_run.run_evaluation``, which does
the work and whose module documents the run: how every result is judged, the
timing protocol, and what the run folder holds. ``--setting`` measures one
planner setting of the config in place of its method and planner, ``--model``
uses one trained model of the config in place of the training run of the
planner config, and with ``--max-load`` a run does not start, and writes
nothing, while the 1-minute load average of the machine is above that value;
its exit code is then ``EXIT_LOADED``, so that a chain of runs can start it
again later.

Comparing methods means comparing their runs on the same scenes. The verdict
on the success criteria C1 to C5 needs the final runs of all three methods.

Usage:
    python scripts/evaluate.py --config configs/evaluation/final_test.yaml
        --setting rrt_connect_p0 --name final_test_rrt_connect_p0
    python scripts/evaluate.py --config configs/evaluation/final_test.yaml
        --setting il_hybrid_n16_b0p05 --model s0 --max-load 2.5
        --name final_test_il_hybrid_n16_b0p05_s0
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from movefree.bench.evaluation_run import MachineLoadedError, run_evaluation
from movefree.bench.runs import EXIT_LOADED, RunError
from movefree.config import EvaluationConfig, load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = REPO_ROOT / "configs"
RUNS_DIR = REPO_ROOT / "runs"

logger = logging.getLogger("evaluate")


def _parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True, help="evaluation config")
    parser.add_argument(
        "--name", required=True, help="name of the run, e.g. evaluation_development_rrt_connect"
    )
    parser.add_argument(
        "--runs-dir", type=Path, default=RUNS_DIR, help="directory of all runs (default: runs/)"
    )
    parser.add_argument(
        "--setting", help="a planner setting of the config, in place of its method and planner"
    )
    parser.add_argument(
        "--model", help="a trained model of the config, in place of that of the planner config"
    )
    parser.add_argument(
        "--max-load",
        type=float,
        help=(
            "the largest 1-minute load average of the machine at which the run starts; above "
            f"it nothing is written and the exit code is {EXIT_LOADED}"
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Runs the benchmark.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code: 0 on success, 1 on failure, ``EXIT_LOADED`` if the
        load of the machine is above ``--max-load`` at the start.
    """
    args = _parse_arguments(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        run_evaluation(
            load_config(args.config, EvaluationConfig),
            args.name,
            runs_dir=args.runs_dir,
            root=REPO_ROOT,
            setting=args.setting,
            model=args.model,
            max_load=args.max_load,
            configs_dir=CONFIGS_DIR,
        )
    except MachineLoadedError as err:
        logger.error("%s", err)
        return EXIT_LOADED
    # Config and robot model errors are ValueErrors. Every error ends in one line, also one
    # after the run folder was made: such a folder has no metrics.json, an unfinished run.
    except (OSError, RunError, ValueError) as err:
        logger.error("error: %s", err)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
