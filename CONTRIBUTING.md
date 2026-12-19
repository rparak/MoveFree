# Contributing to MoveFree

By contributing you agree to follow the [Code of Conduct](https://github.com/rparak/.github/blob/main/CODE_OF_CONDUCT.md). Report security issues privately as described in the [Security Policy](https://github.com/rparak/.github/blob/main/SECURITY.md).

Thank you for your interest. This page says where to ask, how to set up MoveFree, how to test a change, and how to propose it.

## Questions, bugs and proposals

- **Questions and ideas** go to [GitHub Discussions](https://github.com/rparak/MoveFree/discussions).
- **Bugs** go to an issue, with the bug form: the command, the seeds, the versions and the steps that show it.
- **Proposals** go to an issue, with the proposal form, before any code for a change larger than a small fix, so that the approach is agreed first.
- **Security vulnerabilities** are reported privately, never in a public issue, as the [Security Policy](https://github.com/rparak/.github/blob/main/SECURITY.md) describes.

## Setup

MoveFree needs Python 3.11 or newer on macOS (Apple Silicon) or Linux. Windows is untested.

```bash
git clone https://github.com/<your-account>/MoveFree.git && cd MoveFree
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python scripts/fetch_models.py
```

- Clone your fork, as above, or `https://github.com/rparak/MoveFree.git` to try it.
- `toppra` 0.6.3 has no wheel for macOS or Linux and is built from source, so the install needs a C compiler. On macOS: `xcode-select --install`. On Debian or Ubuntu: `sudo apt install build-essential`.
- `scripts/fetch_models.py` downloads the UR5e model from MuJoCo Menagerie into `third_party/` and checks every file against its pinned hash.
- The MuJoCo viewer runs under `mjpython` on macOS (`mjpython examples/plan_scene.py --method il-hybrid --replay`). Without a display, `--image <file>` saves an image instead.
- The versions of MuJoCo, toppra and PyTorch are pinned, because every published result was made with them ([ADR 0010](docs/decisions/0010-pinned-versions-and-robot-limits.md)).

## Tests and what CI runs

```bash
ruff check . && ruff format --check .
pytest tests/unit          # about 3 minutes
pytest tests/integration   # about 7 minutes
```

| Check | What it covers | Where it runs |
| --- | --- | --- |
| Ruff | lint and format | CI, on every push and pull request |
| Unit tests | the library, the scripts and the examples, and the commands and links of the README and the guides | CI, on every push on Linux, on pull requests and on `main` also on macOS |
| Integration tests | the checker against independent geometry, the planners, dataset generation, training, evaluation and the report on small inputs | CI, on pull requests into `main`, on `main` and by hand, on Linux |
| Rendering tests (marker `render`) | images of scenes and replays | CI, in the integration tests on Linux through OSMesa. The two in the unit tests are skipped in the CI of pushes and pull requests, and run in the weekly workflow and locally with a graphics context |
| Stored-run checks (marker `stored_runs`) | the final training configs against the runs they made | locally, after `python scripts/fetch_models.py --release configs/release/v1.0.0.yaml --assets models runs`, skipped without the runs |
| Report rebuild | the final report from the released runs, identical byte for byte | locally ([REPRODUCE.md](docs/REPRODUCE.md), route A) |
| C5(b) reproduction | the same verdicts and bitwise identical paths on 50 scenes per method | by the maintainer, on the machine of the published results |

- The times are rough, on an Apple M2 Pro.
- `pytest -m "not render"` leaves out the tests that need a graphics context. On Linux without a display, install OSMesa (`sudo apt install libosmesa6`) and set `MUJOCO_GL=osmesa` to run them.
- Every Monday a workflow tests `main` with the newest versions of the dependencies that `pyproject.toml` allows.
- CI runs nothing for a draft pull request. On a fork, the first run of a new contributor's pull request may wait for a maintainer's approval.
- A test that writes files writes them into a temporary folder, never into `data/` or `runs/`.

## How to propose a change

1. Fork the repository and make a short-lived branch from `main`, one change per branch.
2. Make the change with its tests, its docs and a line in [CHANGELOG.md](CHANGELOG.md) under "Unreleased".
3. Open a pull request to `main` and fill in its template: what changed and why, the linked issue, and the checks you ran with their results.
4. The maintainer assigns the tier of the change and reviews it accordingly. It is merged with a merge commit after CI is green and the review.

| Tier | Examples | Review |
| --- | --- | --- |
| Small | documentation, a rename, a comment, a new test | a short review and CI |
| Normal | a new function, script or option, a refactoring, a fix outside the parts below | one full review |
| Critical | the collision checker, a planner, the post-processing, the judge, metrics, data generation, pinned versions, anything that changes a published number | a full review, the report rebuild and, for what a planner computes, the C5(b) check, and an ADR where a reader needs the reason |

## The checklist of a pull request

1. Ruff is clean and the unit tests pass.
2. If the change touches the collision checker, a planner, the post-processing or a script, the integration tests pass too.
3. The final report still rebuilds identically from the released runs ([REPRODUCE.md](docs/REPRODUCE.md), route A): `report.md` and `metrics.json` are the same byte for byte.
4. If the change touches what a planner computes, the reproduction check of C5(b) still passes: the same verdicts and bitwise identical paths on its 50 scenes ([REPRODUCE.md](docs/REPRODUCE.md#check-that-the-runs-repeat)). The maintainer runs it on the machine of the published results.
5. New code has tests that fail when the code is wrong.
6. The docs say what changed, where a user would notice it, and `CHANGELOG.md` has a line for it.
7. The conventions of [AGENTS.md](AGENTS.md) hold: units, frames, seeds, parameters in configs, the display names of the methods.

A change that alters a published result needs a new measurement: new stored runs from a clean tree and a new report, in a pull request of its own. The results of v1.0 stay the reference.

## AI-assisted contributions

Contributions made with the help of AI tools are welcome when they are disclosed: say in the pull request which tool was used and for what. The human who opens the pull request is responsible for every line of it, has run the checks above, and can explain the change in the review. [AGENTS.md](AGENTS.md) holds the rules that coding agents read; they are the same rules as for every contributor.

## Stability and versions

MoveFree follows [Semantic Versioning](https://semver.org/). The public API is what the README uses: the module `movefree.setup` (`load_setup` and `Setup`), the planner call `planner.plan(q_start, q_goal, scene, time_budget, *, seed)` and the fields of its result, the command lines of `scripts/`, and the configs in `configs/` with their schemas. The subpackages of `movefree` can be imported, but they are internal: they may change in a minor version, with a line in the CHANGELOG. The examples use some of them and change with them. A part of the public API changes incompatibly only in a major version, after a deprecation that warns with a `DeprecationWarning` for at least one minor version and is listed in the CHANGELOG. A feature that would change a published result comes as an option that is off by default, and the options that stored runs read keep their meaning, so that the released runs still load and the final report still rebuilds.

## Conventions

The rules for code, configs, runs and results are in [AGENTS.md](AGENTS.md). They apply to every contributor, human or agent. The methods and the evaluation protocol are in [docs/SPEC.md](docs/SPEC.md), the reasons behind the key choices in [docs/decisions/](docs/decisions/README.md).

## License

By contributing you agree that your contribution is licensed under the [Apache License 2.0](LICENSE), the license of MoveFree.
