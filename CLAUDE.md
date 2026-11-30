# MoveFree – Rules for Claude Code

## Project
Collision-free planning for a UR5e from A to B in MuJoCo using imitation learning.
Scope, criteria and phases: docs/PROJECT.md. Structure and standards: docs/PROJECT_STRUCTURE.md.
Status: docs/PROGRESS.md. Decisions: docs/DECISIONS.md.

## At the start of a session
Load the project-manager skill.

## Conventions
- All communication, code, comments, docs and commit messages are in English.
- Angles in radians, lengths in meters, time in seconds.
- One shared collision checker, always on a separate MjData, never on simulation data.
- All parameters in YAML under configs/, loaded into typed dataclasses; no magic numbers in code.
- Everything robot-specific only in configs/robots/.
- Every source of randomness has an explicit seed.
- Scene encoding: 3 obstacle slots + mask, obstacles sorted by distance from the base.
- Python: PEP 8, Google docstrings, type hints, Ruff, pytest.

## Rules
- Nothing outside the scope in docs/PROJECT.md; ideas go to docs/BACKLOG.md.
- Before a commit: unit tests pass, Ruff is clean, review by the reviewer agent.
- From phase 2 on: the reviewer agent runs after each module or major change, with a narrow brief, not once on the whole phase; each reviewed increment is committed on the phase branch.
- From phase 1 on: work on one branch per phase (e.g. phase-1-scene-collision); never commit directly to main and never push.
- Never merge into main. At the end of a phase: commit on the phase branch and tell the owner; the owner pushes the branch, opens a pull request on GitHub and merges it after CI is green.
- Datasets only through scripts/generate_dataset.py, experiments only through scripts/, outputs only to data/ and runs/.
- Never overwrite an existing dataset or run.

## Commands
- Tests: `pytest tests/unit` (CI, every push), `pytest tests/integration` (CI, pull requests and pushes to main), `pytest tests/` (full)
- Lint: `ruff check . && ruff format --check .`
- Models: `python scripts/fetch_models.py`
- Dataset: `python scripts/generate_dataset.py --config ...`
- Training: `python scripts/train.py --config ...`
- Evaluation: `python scripts/evaluate.py --config ...`
- Support context: `python scripts/make_support_chat.py`
