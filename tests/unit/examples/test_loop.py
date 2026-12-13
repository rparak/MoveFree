"""The whole loop of the examples with a tiny model: a dataset, a model trained on it, and
the commands that examples/train_model.py prints next, run as printed."""

from __future__ import annotations

import contextlib
import io
import re
import shlex
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace

import yaml

SCENES = 2


def run_example(example: ModuleType, argv: list[str]) -> str:
    """Runs an example that must succeed; returns what it printed."""
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        assert example.main(argv) == 0
    return output.getvalue()


def test_the_printed_commands_plan_and_benchmark_with_the_new_model(
    example_run: SimpleNamespace,
    load_example: Callable[[str], ModuleType],
    repo_root: Path,
    tmp_path: Path,
) -> None:
    # The commands as examples/train_model.py printed them, after examples/make_dataset.py.
    assert "Next: python examples/train_model.py" in example_run.dataset_output
    commands = {
        words[1]: words[2:]
        for line in example_run.training_output.splitlines()
        if re.match(r"\s+python examples/(plan_scene|benchmark)\.py ", line)
        for words in [shlex.split(line)]
    }
    assert set(commands) == {"examples/plan_scene.py", "examples/benchmark.py"}

    # Plan one scene with every method and the new model, as printed.
    planned = run_example(load_example("plan_scene"), commands["examples/plan_scene.py"])
    assert "MoveFree-IL-Hybrid (CVAE)" in planned

    # Benchmark the new model on a few scenes. The printed command compares it with the
    # released model too, which CI does not have: here the new model runs alone.
    benchmark = commands["examples/benchmark.py"]
    new_model = benchmark[: benchmark.index("--training-run", 1)]
    assert new_model == ["--training-run", str(example_run.training_run.resolve())]
    data = yaml.safe_load((repo_root / "configs/examples/benchmark.yaml").read_text("utf-8"))
    config = tmp_path / "benchmark.yaml"
    config.write_text(yaml.safe_dump(data | {"scene_count": SCENES}), encoding="utf-8")
    table = run_example(
        load_example("benchmark"),
        [*new_model, "--config", str(config), "--runs-dir", str(tmp_path / "runs")],
    )
    assert re.search(rf"MoveFree-IL-Hybrid \(CVAE\)\s+{example_run.training_run.name}", table)
    assert f"{SCENES} of {SCENES}" in table
