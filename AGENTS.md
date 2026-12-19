# Instructions for coding agents

MoveFree plans collision-free motions for a UR5e in MuJoCo by imitation learning. The methods, the evaluation protocol and every result are in [docs/SPEC.md](docs/SPEC.md); the reasons behind the key choices are in [docs/decisions/](docs/decisions/README.md). Setup and the workflow of a change are in [CONTRIBUTING.md](CONTRIBUTING.md).

## Commands

```bash
pip install -e ".[dev]"                                       # setup
python scripts/fetch_models.py                                # the UR5e model
ruff check . && ruff format --check .                         # lint
pytest tests/unit                                             # every change
pytest tests/integration                                      # checker, planners, post-processing, scripts
```

## Layout

| Path | What it holds |
| --- | --- |
| `src/movefree/` | the library: `collision`, `scenes`, `robots`, `planning`, `optim` (spline, TOPP-RA), `learning`, `hybrid`, `bench`, `config`, `viz` (replay), `setup.py` |
| `scripts/` | command-line entry points, thin wrappers over the library |
| `examples/` | short tutorials, each with a test in CI |
| `configs/` | every parameter, in YAML; robot-specific values only in `configs/robots/` |
| `tests/unit/`, `tests/integration/` | mirror `src/`, `scripts/` and `examples/` |
| `data/`, `runs/` | datasets and stored runs, not in git |

## Conventions

- **Units:** SI; angles in radians, lengths in meters, times in seconds. In configs, degrees appear only in comments. MuJoCo takes the camera angles, the field of view and the light cone in degrees; they are converted in `movefree.viz.scene` alone.
- **Frames:** one world frame, right-handed, z up; the floor is the plane z = 0. The robot base stands at the world origin (body `base`). The tool center point (TCP) is the site `attachment_site` of the Menagerie model. A box is given by its center in the world frame and its yaw about the world z-axis.
- **Quaternions:** MuJoCo's order w, x, y, z. The only one in the code is built from the box yaw in `movefree.scenes.model`; SciPy rotations are not used.
- **Joint order:** the order of the MJCF and of `configs/robots/ur5e.yaml`: shoulder_pan, shoulder_lift, elbow, wrist_1, wrist_2, wrist_3. Every configuration, limit array, path and model tensor uses it.
- **Time:** no physics is stepped and no controller runs; MuJoCo gives kinematics, distances and images. A path is checked for collisions at samples at most `max_joint_step` apart per joint (0.5°). A timed trajectory is checked for collisions on its spline, and against the velocity and acceleration limits every `check_time_step` (0.001 s) in the post-processing and every `trajectory_check_time_step` (0.00037 s) in the evaluation. A replay plays at 30 frames per second.
- **Tests pin them:** the joint order and the forward kinematics against the published DH parameters in `tests/unit/test_ur5e_model.py`, the box yaw in `tests/unit/scenes/test_scene_and_model.py`, the conversions to degrees in `tests/unit/viz/test_camera.py` and `tests/unit/viz/test_scene.py`.

## Code

- Python 3.11, PEP 8, type hints on every signature, Google-style docstrings, Ruff, pytest.
- No numeric parameter in code: it lives in `configs/` and reaches the code through a typed dataclass of `movefree.config`.
- Every source of randomness takes an explicit seed; no global or unseeded generator.
- Batch operations on arrays on a hot path, not loops over waypoints.
- Errors are specific and loud; nothing is swallowed.
- No dead code, no commented-out code.
- The display names of the methods in every text a user reads: "RRT-Connect (baseline)", "MoveFree-IL (MSE)", "MoveFree-IL (CVAE)", "MoveFree-IL-Hybrid (CVAE)". The keys in code and configs stay `rrt_connect`, `il`, `il_hybrid` ([ADR 0002](docs/decisions/0002-compared-methods.md)).

## Invariants

Do not break these; a change that needs to is a new decision, not a fix.

- **One shared collision checker**, with a safety margin of 0.01 m for evaluation, the baseline and the repair and fallback, and 0.02 m for the expert of a dataset. It runs on its own `MjData`, never on the data of a running simulation ([ADR 0004](docs/decisions/0004-one-shared-collision-checker.md)).
- **Capsule and box collision shapes only.** The checker refuses others; a new shape needs a test against independent geometry first.
- **The seed is a required argument of every query:** `planner.plan(q_start, q_goal, scene, time_budget, *, seed)`.
- **Every planner keeps the same interface and the same post-processing,** and its planning time ends at the geometric path ([ADR 0005](docs/decisions/0005-expert-pipeline-and-fair-comparison.md)).
- **Options that stored runs read stay,** with their meaning, so the released runs still load and the final report still rebuilds.
- **Pinned versions** of MuJoCo, toppra and PyTorch stay; a test pins the MuJoCo distance behaviour ([ADR 0010](docs/decisions/0010-pinned-versions-and-robot-limits.md)).
- **No change of a published result without a new measurement:** new stored runs from a clean tree, and a new report.

## Runs and results

- Experiments run only through `scripts/`; outputs go only to `data/` and `runs/`. A dataset or a run is never overwritten; a new attempt gets a new folder.
- A run that is cited comes from a clean work tree: the second line of its `git_commit.txt` reads `work tree clean`. A folder without `metrics.json` is unfinished and is not cited.
- A number is reported only if it comes from a stored run or a dataset manifest, with the run named. Say over which queries a statistic is taken.
- Methods are compared on the same scenes, with the same judge and post-processing. The benchmark judges every result itself.
- A time is reported only from a run on a quiet machine: one process, nothing else running, `--max-load` given, the load stored with the run.
- The final test and the OOD sets are never used for selection or tuning.
- Results are judged as in [ADR 0009](docs/decisions/0009-how-results-are-judged.md).

## The gate of a change

1. Ruff is clean and `pytest tests/unit` passes.
2. `pytest tests/integration` passes when the change touches the checker, a planner, the post-processing or a script.
3. The final report rebuilds from the released runs with `report.md` and `metrics.json` identical ([REPRODUCE.md](docs/REPRODUCE.md)).
4. A change to what a planner computes also passes the C5(b) reproduction check: the same verdicts and bitwise identical paths.
5. `CHANGELOG.md` has a line for the change under "Unreleased".

## Review checklist

Review every change before it is merged, read-only: report findings, do not edit.

- New code has tests that would fail if the code were wrong: they assert outcomes, not only that the code runs.
- Joint limits: every configuration that is sampled, interpolated or generated by a model respects the limits of the robot config.
- Units, seeds, parameters and the checker as above; no degrees entering through a constant or a comment.
- Nothing writes into `data/` or `runs/` outside a script, and nothing overwrites an existing dataset or run.
- Report each finding with its severity (blocker, major, minor), file and line, the input that shows it, and a fix. A failing check is a blocker.
- A mutation run, a deliberate bug to see whether a test catches it, goes into a separate worktree or a temporary copy, never into the working tree.
