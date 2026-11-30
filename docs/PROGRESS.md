# Project Status
Updated: 2026-11-30

## Current phase
Phase 1 – Scene and collision checker (delivered on the branch `phase-1-scene-collision`; waiting for the owner's pull request)

## Phases
| Phase | Status | Note |
|---|---|---|
| 0. Setup | done | CI is green on ubuntu-latest and macos-latest for `main` at `82d8d61` |
| 1. Scene and collision checker | done | on the branch `phase-1-scene-collision`, not yet merged; solvability of the scenes is measured in phase 2 |
| 2. Expert, dataset and benchmark | pending | (1) measure the homotopy class distribution (left / right / over) as soon as RRT-Connect runs, and adjust the obstacle ranges if one class is strongly underrepresented; (2) every timed trajectory is checked densely against the velocity and acceleration limits; TOPP-RA uses the interpolation constraint discretization, a configurable gridpoint count and an optional safety margin on the limits, all set in `configs/planners/`; a unit test fails if a timed trajectory exceeds a limit |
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
- Phase 0 completed: CI passed on both runners for `main` at `82d8d61`, including the source build of `toppra` 0.6.3 on Linux.
- Phase 0 follow-up on `main`: `toppra` pinned to 0.6.3, review skill renamed to movefree-code-review, limits wording in `docs/PROJECT.md`, branch and pull-request rules in `CLAUDE.md`.
- `movefree.robots`: binding of a robot config to a MuJoCo model (joint indices, limit arrays, base, mount bodies, tool site), validated against the model.
- `movefree.scenes`: scene description (start, goal, up to 3 box obstacles), scene model builder (robot, floor and obstacles added in code, the vendored MJCF is not edited), scene encoding (3 slots + mask, sorted by distance from the base), random scene generator (obstacle first, deterministic per seed, `direct_path` filter).
- `movefree.collision`: shared checker on its own `MjData`; exact distances between robot and obstacles, floor and itself; configuration and segment checks in steps of 0.5°, obstacle clearance.
- Configs: `configs/scenes/train.yaml`, `configs/scenes/ood.yaml`, `configs/collision/checker.yaml`; robot config extended with `base_body`, `mount_bodies`, the start and goal ranges and the collision model setting.
- Tests: unit tests on an analytic three-link test arm with hand-computed distances (run in CI without the UR5e); integration tests on the UR5e with fixed scenes of known outcome (`tests/fixtures/ur5e_collision_cases.yaml`) and the full scene pipeline for both scene configs.
- Scene ranges and the scene decisions recorded in `docs/PROJECT.md` and `docs/DECISIONS.md`.
- Obstacle count drawn once per scene: 1,000 in-distribution scenes with 1–3 obstacles now have 327 / 319 / 354 scenes with 1 / 2 / 3 obstacles (385 / 375 / 240 with the count drawn per layout).
- Start and goal sampling narrowed (joint ranges and tool direction within ±90° of the obstacle): the median joint-space distance fell from 5.76 rad to 3.10 rad over 1,000 in-distribution scenes (OOD: 5.74 rad to 3.34 rad); OOD scenes use the same ranges.
- Wrist flange checked as a capsule (`collision.cylinders_as_capsules` in the robot config); permanent oracle test of the checker against independent geometry (`tests/integration/test_checker_oracle.py`); plain-MuJoCo reproduction of the distance issue in `scripts/repro_mujoco_box_capsule.py`.
- Collision checker fixed before the commit: MuJoCo reports a link that passes through a thin plate as not colliding, so the checker now tests the link axis against every obstacle box itself. Found by the reviewer agent; 40 of 300 OOD scenes had been affected. Over 4,000 scenes generated afterwards, independent geometry finds no start or goal closer than the safety margin to an obstacle.

## Next step
- Owner: push `phase-1-scene-collision`, open the pull request and merge it after CI is green.
- Phase 2 on the branch `phase-2-expert-dataset-benchmark`: RRT-Connect on the shared collision checker with `configs/planners/rrt_connect.yaml`, then shortcut and prune, then the solvability measurement of the scene ranges, homotopy labels and their distribution, dataset generation with manifest, spline + TOPP-RA with the limit check, and the benchmark script.

## Known issues
- Whether most scenes are solvable by RRT-Connect is unknown until the planner exists. The scene ranges, the start and goal ranges and the safety margin of 0.01 m are starting values.
- `mj_geomDistance` is wrong for a capsule whose axis passes through a box; the checker has its own test for this pair of shapes (`docs/DECISIONS.md`, 2026-11-30). The verification covers capsules against boxes, the floor plane and other capsules, and boxes against boxes for the obstacle layout; the checker refuses any other collision shape, which needs independent geometry first. Reporting the issue upstream is in `docs/BACKLOG.md`, with `scripts/repro_mujoco_box_capsule.py` as the reproduction.
- One collision check of a UR5e configuration costs about 35 µs with one obstacle (15 µs in an empty scene); to be measured against the planning time limit in phase 2.
- Ad-hoc TOPP-RA runs (toppra 0.6.3, default settings, 3-waypoint paths, UR5e limits) exceeded the acceleration limit by several percent, and the velocity limit slightly, between grid points. These were throwaway checks without a stored script; in toppra 0.6.3 the acceleration constraint already uses the interpolation discretization by default, so the gridpoint count and the margin are the settings to look at. The resulting requirement is in the phase 2 row of the phase table.
- The numbers on obstacle counts and start–goal distance in this file come from throwaway runs of 1,000 seeds (0–999) with the shipped configs and the final collision model (fixed checker, capsule wrist), not from a stored run; they can be regenerated with the scene generator.
- `configs/scenes/train.yaml` and `configs/scenes/ood.yaml` still use 1 obstacle; the generator is tested with 1–3.
