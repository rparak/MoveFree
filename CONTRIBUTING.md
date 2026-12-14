# Contributing to MoveFree

Thank you for your interest. This page says how to set up MoveFree, how to test a change, and how to propose it.

## Setup

MoveFree needs Python 3.11 or newer on macOS (Apple Silicon) or Linux. Windows is untested.

```bash
git clone https://github.com/rparak/MoveFree.git && cd MoveFree
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python scripts/fetch_models.py
```

- `toppra` 0.6.3 has no wheel for macOS or Linux and is built from source, so the install needs a C compiler. On macOS: `xcode-select --install`. On Debian or Ubuntu: `sudo apt install build-essential`.
- `scripts/fetch_models.py` downloads the UR5e model from MuJoCo Menagerie into `third_party/` and checks every file against its pinned hash.
- The MuJoCo viewer runs under `mjpython` on macOS (`mjpython examples/plan_scene.py --method il-hybrid --replay`). Without a display, `--image <file>` saves an image instead.
- The versions of MuJoCo, toppra and PyTorch are pinned, because every published result was made with them ([ADR 0010](docs/decisions/0010-pinned-versions-and-robot-limits.md)).

## Tests and lint

```bash
ruff check . && ruff format --check .
pytest tests/unit          # about 3 minutes
pytest tests/integration   # about 7 minutes
```

- The unit tests run in CI on every push. The integration tests run on pull requests into `main` and on `main`.
- Tests that render need a graphics context and are skipped without one.
- A test that writes files writes them into a temporary folder, never into `data/` or `runs/`.

## Before you open a pull request

1. Ruff is clean and the unit tests pass.
2. If the change touches the collision checker, a planner, the post-processing or a script, the integration tests pass too.
3. The final report still rebuilds identically from the released runs ([REPRODUCE.md](docs/REPRODUCE.md), route A): `report.md` and `metrics.json` are the same byte for byte.
4. If the change touches what a planner computes, the reproduction check of C5(b) still passes: the same verdicts and bitwise identical paths on its 50 scenes ([REPRODUCE.md](docs/REPRODUCE.md#check-that-the-runs-repeat)).

A change that alters a published result needs a new measurement: new stored runs from a clean tree and a new report. The results of v1.0 stay the reference.

## How to propose a change

1. Open an issue first for anything larger than a small fix, so the direction can be agreed.
2. Make a short-lived branch from `main`, one change per branch.
3. Open a pull request to `main`. Say what changed, why, and which of the checks above you ran, with their results.
4. The pull request is merged with a merge commit after CI is green and a review. The branch is deleted after the merge.

## Conventions

The rules for code, configs, runs and results are in [AGENTS.md](AGENTS.md). They apply to every contributor, human or agent. The methods and the evaluation protocol are in [docs/SPEC.md](docs/SPEC.md), the reasons behind the key choices in [docs/decisions/](docs/decisions/README.md).

## License

By contributing you agree that your contribution is licensed under the [Apache License 2.0](LICENSE).
