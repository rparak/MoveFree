"""Makes a small dataset of expert paths, the first step of training a model.

The expert is RRT-Connect with shortcut and prune, the planner that the learned
methods imitate. For every scene of the dataset (a random start, goal and box on
the direct motion) it plans once per planner seed; every path is kept, so the
model sees that the box can be passed on different sides. The scenes are split
into training scenes and validation scenes, on which the training selects its
model.

The example calls the library functions that ``scripts/generate_dataset.py``
calls for the published dataset, with the expert of
``configs/examples/dataset.yaml``. Its scene seeds start at 900000, above every
published set (``configs/README.md``).

The next step is ``python examples/train_model.py``, which takes the newest
dataset of this example by default.

Usage:
    python examples/make_dataset.py
    python examples/make_dataset.py --scenes 100 --seed 910000 --workers 4
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import sys
from pathlib import Path

from movefree.bench import RunError, WorkerError
from movefree.config import DatasetConfig, SplitConfig, load_config
from movefree.learning import GenerationError, generate_dataset, new_dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_CONFIG = REPO_ROOT / "configs" / "examples" / "dataset.yaml"
DATA_DIR = REPO_ROOT / "data"
NAME = "example"
# Every published scene has a lower seed (configs/README.md).
FIRST_FREE_SEED = 900000
FULL_SIZE = """For the full size of the published dataset (20,000 training scenes, about 5.5 h
with 12 processes on an Apple M2 Pro; an interrupted run continues with --resume):
    python scripts/generate_dataset.py --config configs/datasets/final.yaml \\
        --name my_dataset --workers 12"""


def main(argv: list[str] | None = None) -> int:
    """Makes the dataset and prints where it is and what comes next."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scenes", type=int, default=24, help="training scenes (default: 24)")
    parser.add_argument(
        "--seed", type=int, default=900000, help="seed of the first scene (default: 900000)"
    )
    parser.add_argument("--workers", type=int, default=2, help="processes of the expert")
    parser.add_argument(
        "--data-dir", type=Path, default=DATA_DIR, help="directory of all datasets (default: data/)"
    )
    args = parser.parse_args(argv)
    if args.scenes < 1 or args.seed < 0 or args.workers < 1:
        parser.error("--scenes and --workers must be at least 1, --seed must not be negative")
    if args.seed < FIRST_FREE_SEED:
        print(
            f"warning: scene seeds below {FIRST_FREE_SEED} may be scenes of the published sets "
            "(configs/README.md)",
            file=sys.stderr,
        )
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    # 1. The dataset config: the expert of the example, with the scenes asked for. One
    #    validation scene follows for every four training scenes, and at least two.
    validation = max(2, args.scenes // 4)
    config = dataclasses.replace(
        load_config(EXAMPLE_CONFIG, DatasetConfig),
        splits=(
            SplitConfig("train", first_scene_seed=args.seed, scene_count=args.scenes),
            SplitConfig("validation", args.seed + args.scenes, scene_count=validation),
        ),
    )

    # 2. A new dataset folder, <YYYY-MM-DD_HHMM>_example, with the resolved configuration
    #    and the git commit of the code. An existing dataset is never overwritten.
    try:
        dataset_dir = new_dataset(config, NAME, args.data_dir, REPO_ROOT)
    # Config and robot model errors are ValueErrors; a RunError if the folder exists.
    except (OSError, RunError, ValueError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1

    # 3. The expert plans every query, in parallel; each one is logged as it finishes.
    resume = f"continue with: python scripts/generate_dataset.py --resume {dataset_dir}"
    try:
        manifest = generate_dataset(dataset_dir, REPO_ROOT, workers=args.workers)
    except (GenerationError, OSError, RunError, ValueError, WorkerError) as err:
        print(f"error: {err}\n{resume}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print(f"interrupted; {resume}", file=sys.stderr)
        return 1

    print(f"\nWrote the dataset {dataset_dir.resolve()}")
    for split, content in manifest["splits"].items():
        print(f"  {split}: {content['paths']} paths of {content['scene_seeds']['count']} scenes")
    print("\nNext: python examples/train_model.py")
    print(f"\n{FULL_SIZE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
