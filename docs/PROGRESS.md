# Project Status
Updated: 2026-11-29

## Current phase
Phase 0 – Setup (all items delivered; waiting for the first green CI run)

## Phases
| Phase | Status | Note |
|---|---|---|
| 0. Setup | in progress | skeleton committed and reviewed; done once CI is green after the first push |
| 1. Scene and collision checker | pending | |
| 2. Expert, dataset and benchmark | pending | |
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
- `scripts/make_support_chat.py`, CI workflow (Ruff + unit tests on ubuntu-latest and macos-latest), skills project-manager and code-review, reviewer agent.
- Reviewer pass over the whole skeleton; its findings are fixed (YAML 1.2 number parsing, download retries, stricter `model_source` validation, tests for the scripts).
- Documents renamed to the names the docs refer to: `docs/PROJECT.md`, `docs/PROJECT_STRUCTURE.md`.

## Next step
- Push and confirm that CI is green on both runners; then mark phase 0 as done.
- Phase 1, starting with 1 obstacle: scene config schema and `configs/scenes/train.yaml`, robot loading from the config (`movefree.robots`), then the shared collision checker on a separate `MjData` with fixtures of known collision outcomes, then the random scene generator and the scene encoding.

## Known issues
- CI has not run yet; the workflow was checked only by running its steps locally on macOS arm64.
- `docs/PROJECT.md` states that velocity and acceleration limits follow the UR5e datasheet, but the datasheet has no acceleration limits; the value in use is recorded in `docs/DECISIONS.md`.
- The project skills were created mid-session and were not yet listed by Claude Code; at the start of the next session check that `project-manager` is discovered and which `code-review` is loaded (a built-in skill has the same name).
- `toppra` resolves to 0.6.3 on macOS arm64 (built from source; later releases ship no macOS wheel and no sdist) and to 0.6.11 on Linux. Decide before phase 2 whether to pin one version for both platforms.
