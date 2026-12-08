"""Times the inference of a trained model on the CPU and on a GPU.

``docs/PROJECT.md`` asks for the inference of IL to be reported on the CPU and
on the GPU apart; IL-Hybrid is reported on the CPU, the hardware of
RRT-Connect. This script asks a model for the N candidates of a learned
setting of an evaluation config, for every scene of that config, once on each
device of the timing config, and measures the wall-clock time of each call:
the forward pass of the model with its random numbers. It is the time of the
model alone, a lower bound of the sampling step of a planner, which also
encodes the scene and orders the candidates. N and the seed come from the
setting as in ``scripts/evaluate.py``, so the candidates are those of the
benchmark; the largest difference between the candidates of a GPU and of the
CPU is reported too, since float32 on a GPU need not give the same bits.

Timing protocol (``docs/PROJECT.md``): one process, one call at a time, the
warm-up queries of the evaluation config left out on every device, the threads
of PyTorch on the CPU as in the timed runs, the thread environment and the load
average of the machine stored at the start and at the end. With ``--max-load``
the run does not start above that value and exits with ``EXIT_LOADED``, as
``scripts/evaluate.py`` does. A device that the machine lacks is reported as
unavailable.

The run folder holds the resolved configuration, the git commit, the
environment (with the GPU) and ``metrics.json``: per device whether it was
available, the number of timed calls and the mean, median, 95th percentile,
smallest and largest time of a call.

Usage:
    python scripts/measure_inference.py --config configs/evaluation/final_test.yaml
        --setting il_n16 --model s0 --max-load 1.1 --name inference_final_test_s0
"""

from __future__ import annotations

import argparse
import datetime
import logging
import sys
import time
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch

from movefree.bench.runs import (
    METRICS_FILE,
    RunError,
    create_run,
    load_average,
    thread_environment,
    write_json,
)
from movefree.config import (
    LEARNED_METHODS,
    CollisionConfig,
    EvaluationConfig,
    ILHybridPlannerConfig,
    ILPlannerConfig,
    InferenceTimingConfig,
    RobotConfig,
    SceneConfig,
    load_config,
    to_data,
)
from movefree.hybrid import CANDIDATE_STREAM, load_model
from movefree.learning import PathModel, stream_seed
from movefree.scenes import SceneGenerationError, SceneGenerator, encode_scene

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = REPO_ROOT / "configs"
RUNS_DIR = REPO_ROOT / "runs"
TIMING_CONFIG = CONFIGS_DIR / "analysis" / "inference.yaml"
EXIT_LOADED = 3
"""Exit code of a run that did not start because the machine was loaded."""
_P95 = 95.0

logger = logging.getLogger("measure_inference")


def device_available(name: str) -> bool:
    """Whether this machine and this build of PyTorch have a device."""
    return {
        "cpu": True,
        "mps": torch.backends.mps.is_available(),
        "cuda": torch.cuda.is_available(),
    }[name]


def statistics(times: list[float]) -> dict[str, float] | None:
    """Mean, median, 95th percentile, smallest and largest of some times; ``None`` without any."""
    if not times:
        return None
    values = np.array(times)
    return {
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, _P95)),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def time_device(
    model: PathModel,
    device: str,
    inputs: list[np.ndarray],
    samples: int,
    seed: int,
    warmup: int,
) -> tuple[dict[str, Any], list[np.ndarray]]:
    """Asks the model for the candidates of every scene on one device and times every call.

    Args:
        model: The model; it is moved to the device and back to the CPU.
        device: Name of the device.
        inputs: Raw scene encodings, one per scene.
        samples: Number N of candidates per scene.
        seed: Seed of the candidates of every scene.
        warmup: Number of calls at the start left out of the statistics.

    Returns:
        What was measured on the device, and the candidates of every scene.
    """
    model.to(torch.device(device))
    try:
        times, candidates = [], []
        for x in inputs:
            started = time.perf_counter()
            paths = model.sample(x, samples, seed)
            times.append(time.perf_counter() - started)
            candidates.append(paths)
    finally:
        model.to(torch.device("cpu"))
    timed = times[warmup:]
    return {
        "available": True,
        "timed_calls": len(timed),
        "time_s": statistics(timed),
    }, candidates


def scene_inputs(generator: SceneGenerator, evaluation: EvaluationConfig) -> list[np.ndarray]:
    """The raw encodings of the scenes of an evaluation config, as a planner encodes them.

    A seed without a valid scene is left out, as the benchmark leaves it out
    of its queries.
    """
    base_position = generator.base_position
    inputs = []
    for scene_seed in evaluation.scene_seeds:
        try:
            scene = generator.generate(scene_seed)
        except SceneGenerationError:
            continue
        inputs.append(encode_scene(scene, base_position))
    return inputs


def _parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True, help="evaluation config")
    parser.add_argument(
        "--setting", required=True, help="a learned setting of the config, which gives N"
    )
    parser.add_argument("--model", required=True, help="a trained model of the config")
    parser.add_argument("--name", required=True, help="name of the run")
    parser.add_argument(
        "--timing", type=Path, default=TIMING_CONFIG, help="timing config (default: shipped)"
    )
    parser.add_argument(
        "--runs-dir", type=Path, default=RUNS_DIR, help="directory of all runs (default: runs/)"
    )
    parser.add_argument(
        "--max-load",
        type=float,
        help=f"largest 1-minute load at which the run starts; above it the exit code is "
        f"{EXIT_LOADED}",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Times the inference of a model on every device of the timing config.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code: 0 on success, 1 on failure, ``EXIT_LOADED`` if the
        load of the machine is above ``--max-load`` at the start.
    """
    args = _parse_arguments(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        load_at_start = load_average()
        logger.info("load average at the start: %s", load_at_start)
        if args.max_load is not None and load_at_start["1_min"] > args.max_load:
            logger.error(
                "not started: the 1-minute load average %.2f is above %.2f",
                load_at_start["1_min"],
                args.max_load,
            )
            return EXIT_LOADED
        timing = load_config(args.timing, InferenceTimingConfig)
        evaluation = load_config(args.config, EvaluationConfig)
        setting = evaluation.setting(args.setting)
        if setting.method not in LEARNED_METHODS:
            raise ValueError(f"the setting {setting.name} is not of a learned method")
        schema = ILPlannerConfig if setting.method == "il" else ILHybridPlannerConfig
        planner = load_config(CONFIGS_DIR / setting.planner, schema)
        samples = planner.candidates if setting.candidates is None else setting.candidates
        planner_seed = (
            evaluation.planner_seed if setting.planner_seed is None else setting.planner_seed
        )
        trained = evaluation.model(args.model)
        robot = load_config(CONFIGS_DIR / evaluation.robot, RobotConfig)
        scenes = load_config(CONFIGS_DIR / evaluation.scenes, SceneConfig)
        collision = load_config(CONFIGS_DIR / evaluation.collision, CollisionConfig)
        model = cast(
            PathModel,
            load_model(robot, trained.training_run, "selected", timing.cpu_threads, REPO_ROOT),
        )
        inputs = scene_inputs(SceneGenerator(robot, scenes, collision, REPO_ROOT), evaluation)
        if len(inputs) <= evaluation.warmup_queries:
            raise ValueError(
                f"the config gives {len(inputs)} scenes, no more than its "
                f"{evaluation.warmup_queries} warm-up queries"
            )
        seed = stream_seed(planner_seed, CANDIDATE_STREAM)
        config = {
            "script": Path(__file__).name,
            "timing": to_data(timing),
            "evaluation": to_data(evaluation),
            "setting": setting.name,
            "model": args.model,
            "training_run": str(trained.training_run),
            "samples": samples,
            "planner_seed": planner_seed,
            "candidate_seed": seed,
            "max_load": args.max_load,
            "torch_threads": torch.get_num_threads(),
            "thread_environment": thread_environment(),
        }
        run_dir = create_run(args.runs_dir, args.name, datetime.datetime.now(), config, REPO_ROOT)
    # Config, training run, checkpoint and robot model errors are ValueErrors.
    except (OSError, RunError, ValueError) as err:
        logger.error("error: %s", err)
        return 1

    devices: dict[str, Any] = {}
    on_cpu = None
    for device in timing.devices:
        if not device_available(device):
            devices[device] = {"available": False}
            continue
        devices[device], candidates = time_device(
            model, device, inputs, samples, seed, evaluation.warmup_queries
        )
        if device == "cpu":
            on_cpu = candidates
        elif on_cpu is not None:
            devices[device]["max_difference_from_cpu_rad"] = float(
                max(
                    np.max(np.abs(other - cpu))
                    for other, cpu in zip(candidates, on_cpu, strict=True)
                )
            )
        logger.info("%s: %s", device, devices[device])
    load_at_end = load_average()
    write_json(
        run_dir / METRICS_FILE,
        {
            "scenes": len(inputs),
            "devices": devices,
            "load_average": {"start": load_at_start, "end": load_at_end},
        },
    )
    logger.info("wrote %s", run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
