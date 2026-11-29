# Project Status
Updated: 2026-11-29

## Current phase
Phase 0 – Setup (all items delivered; waiting for the first green CI run)

## Phases
| Phase | Status | Note |
|---|---|---|
| 0. Setup | in progress | skeleton committed and reviewed; done once CI is green after the first push |
| 1. Scene and collision checker | pending | |
| 2. Expert, dataset and benchmark | pending | requirement: every timed trajectory is checked densely against the velocity and acceleration limits; TOPP-RA uses the interpolation constraint discretization, a configurable gridpoint count and an optional safety margin on the limits, all set in `configs/planners/`; a unit test fails if a timed trajectory exceeds a limit |
| 3. IL models | pending | |
| 4. IL-Hybrid | pending | |
| 5. Evaluation | pending | |

## Latest results (criteria in docs/PROJECT.md)
| ID | Measured | Run |
|---|---|---|
| C1 | – | |
| C2 | – | |
| C3 | – | |
| C4 | – | |

## Done in the last session
- Repository layout, `pyproject.toml` (dependencies, Ruff, pytest), `LICENSE`, `NOTICE`, `README.md`, `CLAUDE.md`, `.gitignore`.
- `movefree.config`: strict YAML loader into typed dataclasses (unknown, missing and duplicate keys, wrong types and invalid values raise `ConfigError`) and the robot schema, with unit tests.
- `configs/robots/ur5e.yaml`: joint names and limits; position and velocity from the UR5e datasheet, elbow limited to ±180°, acceleration 5.0 rad/s² (see `docs/DECISIONS.md`).
- `scripts/fetch_models.py`: downloads the UR5e model from MuJoCo Menagerie at a pinned commit and verifies every file; smoke test that the model loads in MuJoCo 4.0.1 and matches the config.
- `scripts/make_support_chat.py`, CI workflow (Ruff + unit tests on ubuntu-latest and macos-latest), skills project-manager and movefree-code-review, reviewer agent.
- Reviewer pass over the whole skeleton; its findings are fixed (YAML 1.2 number parsing, download retries, stricter `model_source` validation, tests for the scripts).
- Documents renamed to the names the docs refer to: `docs/PROJECT.md`, `docs/PROJECT_STRUCTURE.md`.
- Follow-up before phase 1: `toppra` pinned to 0.6.3, review skill renamed to movefree-code-review, limits wording in `docs/PROJECT.md` corrected, branch and pull-request rules added to `CLAUDE.md`.

## Next step
- Owner pushes `main`; once CI is green on both runners, mark phase 0 as done.
- Phase 1 on the branch `phase-1-scene-collision` (merged by the owner through a pull request), starting with 1 obstacle: scene config schema and `configs/scenes/train.yaml`, robot loading from the config (`movefree.robots`), then the shared collision checker on a separate `MjData` with fixtures of known collision outcomes, then the random scene generator and the scene encoding.

## Known issues
- CI has not run yet; the workflow was checked only by running its steps locally on macOS arm64. On Linux `toppra` 0.6.3 is compiled from source for the first time there.
- Ad-hoc TOPP-RA runs (toppra 0.6.3, default settings, 3-waypoint paths, UR5e limits) exceeded the acceleration limit by several percent, and the velocity limit slightly, between grid points. These were throwaway checks without a stored script; in toppra 0.6.3 the acceleration constraint already uses the interpolation discretization by default, so the gridpoint count and the margin are the settings to look at. The resulting requirement is in the phase 2 row of the phase table.
