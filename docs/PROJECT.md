# MoveFree – Project Description

November 27, 2026 · License: Apache 2.0

> Single source of truth for scope, methods, success criteria, evaluation protocol and phases.
> Code structure and engineering standards: `docs/PROJECT_STRUCTURE.md`. Decisions and their rationale: `docs/DECISIONS.md`.

## Project Goal

MoveFree is a collision-free motion planner for a robotic arm, moving from configuration A to configuration B, that learns from demonstrations of a classical planner (imitation learning). The project compares three approaches: classical RRT-Connect, pure imitation learning, and a hybrid that checks the learned path and repairs it locally.

**Main question:** how much faster does a learned model plan a path compared to RRT-Connect, and what success rate does it maintain? The expected result is that IL-Hybrid matches the success rate of RRT-Connect with a planning time close to pure IL.

**Learning objective:** gain hands-on experience with imitation learning, in particular the multimodality problem (regression averaging paths through an obstacle) and its solution with a generative model (CVAE).

The deliverable is an open-source Python library, `movefree`, for MuJoCo with a reproducible benchmark, released under the Apache 2.0 license.

## Success Criteria

The project is successful when the following targets are met on the in-distribution test set. Results that miss a target are still reported, with an analysis of why. Other documents refer to the criteria by their ID.

| ID | Criterion | Target |
| --- | --- | --- |
| C1 | IL-Hybrid success rate | ≥ 99 % of the RRT-Connect success rate |
| C2 | IL-Hybrid planning time | median ≥ 5× lower than RRT-Connect |
| C3 | Pure IL success rate | ≥ 80 % of queries with a collision-free path that reaches the goal, with N candidates (N fixed in phase 4 before the final evaluation) |
| C4 | CVAE vs. MSE | CVAE has a higher success rate and covers more homotopy classes |
| C5 | Reproducibility | every reported number can be regenerated from a stored config, seed and dataset version |

C4 compares the models at n = 1: the per-sample success rate of the CVAE against that of the MSE baseline, with the class coverage of the CVAE samples (`docs/DECISIONS.md`, 2026-12-03 and 2026-12-05).

## Scope

The project uses a single UR5e robot in MuJoCo simulation, without a gripper, in a static scene.

| Item | Choice |
| --- | --- |
| Robot | UR5e (6 DOF), model from MuJoCo Menagerie |
| Simulator | MuJoCo 4.0.1 |
| Task | motion from a random configuration A to B; both are sampled from restricted joint ranges, such that the straight joint-space motion between them is collision-free without the obstacle |
| Obstacles | one random box placed on the direct path: on the tool position of the straight joint-space motion from A to B, so that every scene needs a way around it (size, orientation and place on the path are random); the box may float |
| Floor | the plane z = 0 under the robot base, a collision object in every scene |
| Scene state | read directly from MuJoCo (ground truth), no camera or perception |
| Limits | joint position and velocity limits per the UR5e datasheet; acceleration limit 5.0 rad/s² from the official ur_moveit_config (UR does not publish acceleration limits); elbow limited to ±180°, see `docs/DECISIONS.md` |

**Out of scope:** gripper and object manipulation, dynamic obstacles, cameras, VLA and VLM models, multiple robots, deployment on a real robot. The code is written so that the robot and scene can be swapped via configuration.

## Compared Methods

All three methods are tested on the same scenes, with the same planning time limit, and go through the same post-processing to ensure a fair comparison.

| Method | What it does | Fails when | Expectation |
| --- | --- | --- | --- |
| **RRT-Connect** | classical planner from A to B, no learning | no path found within the time limit | highest success rate, slowest, variable planning time |
| **IL** | CVAE generates the whole path at once; the path is only checked | path collides | fastest, lower success rate, especially out of distribution |
| **IL-Hybrid** | IL path → check → local RRT repair of colliding segments → full RRT fallback if needed | even the fallback finds no path within the limit | success rate on par with RRT-Connect, planning time close to IL |

**Planning time limit:** 5 s per query for every method. For IL-Hybrid the limit covers the whole pipeline (sampling, check, repair and fallback).

**Planning time** is the wall-clock time from the query to the geometric path: for RRT-Connect the search and shortcut and prune; for IL the sampling of the candidates and their check; for IL-Hybrid sampling, check, local repair and fallback. The 5 s limit applies to this time. Post-processing time (spline with recheck and TOPP-RA) is measured and reported separately; it is the same step for every method and is not part of the planning time. Every method reports a breakdown of its planning time by step.

IL generates the whole path at once (K waypoints in a single forward pass), not step by step in closed loop. This is simpler, fast, and directly comparable to RRT-Connect, which also returns a whole path.

## Expert Pipeline and Dataset

The expert is the same code as the RRT-Connect baseline. It is used in two modes:

- **Dataset generation** (fast): steps 1–3 only.
- **Planning and evaluation** (full): steps 1–5, the same post-processing for all three methods.

1. **Scene generator:** query first. A and B are sampled from restricted joint ranges; their straight joint-space motion must be collision-free in the scene without the obstacle, where only the floor and the robot itself can be in the way. One box is then placed on that motion: on the tool position of the configuration at a sampled fraction of the way from A to B, shifted by a small random offset that keeps this tool position inside the box, with a random size and yaw. At A and B the robot must keep the endpoint clearance of the scene config, 0.02 m, from the floor and between its own links, or another pair is drawn, and from the box; if the box is closer, another size is tried and, after a few sizes, another pair. The direct motion then collides with the box by construction, which is checked. A pair whose goal is proven unreachable is rejected: the links that the first joints move cannot get from A to B past the box, whatever the other joints do. A pair for which nothing is proven is kept; scenes are not selected by whether RRT-Connect solves them.
2. **RRT-Connect** in joint space finds a collision-free path. It is seeded, so results are reproducible.
3. **Shortcut and prune** remove detours and redundant waypoints; every segment is checked in steps of at most 0.5° per joint.
4. **A cubic spline** is fitted through the waypoints and rechecked in steps of at most 0.5° per joint. Where it comes too close to an obstacle, a waypoint is inserted and the spline is refitted.
5. **TOPP-RA** times the spline within the UR5e velocity and acceleration limits. The result is time-optimal **along the given geometric path**, not globally time-optimal.

The model learns waypoints after step 3, so splines and time parametrization are not needed for the dataset. This makes data generation several times faster.

**Safety margins.** Evaluation, the RRT-Connect baseline of the benchmark, and the repair and fallback of IL-Hybrid use the safety margin of the collision config, 0.01 m. The expert plans the paths of a dataset with a margin of 0.02 m (dataset config, dataset generation only), so that a model that copies a path with a small error still passes the evaluation. The scene generator keeps at least that margin at A and B (the endpoint clearance), so that the expert can plan in every scene. Scene surveys plan with the 0.01 m of the collision config, like the evaluation: they tell which scenes the baseline solves; the classes of the paths of the expert at 0.02 m are reported with the dataset.

**The collision checker** is a single shared component used by the expert, the spline recheck, IL and IL-Hybrid. It runs on a separate `MjData`, never on the data of the running simulation, checks configurations and the segments between them, and measures obstacle clearance (`mj_geomDistance`).

**Model input.** The network needs a fixed-size input. A scene has one obstacle; the encoding keeps three obstacle slots, so that it does not change if scenes with more obstacles are added later (`docs/BACKLOG.md`). Each scene is encoded as:

- configuration A and configuration B (6 joint angles each),
- exactly 3 obstacle slots, each with position (3), size (3), orientation (yaw, as sin/cos) and a presence flag,
- unused slots are filled with zeros and marked absent by the flag (mask).

Obstacles are sorted in a fixed order (by distance from the robot base), so the same scene always gives the same input.

**Homotopy class (operational definition).** For each obstacle, the path of the tool center point (TCP) is classified by how it passes the obstacle relative to the A → B direction: **left**, **right**, **over** or **under** (a box that floats can be passed below). The homotopy class of a path is the tuple of these labels over all obstacles. It is used to measure the diversity of the dataset and the coverage of CVAE samples.

**Dataset:**

| Item | Content |
| --- | --- |
| Model input | configurations A and B, 3 obstacle slots with mask |
| Model target | waypoints after shortcut/prune, resampled to a fixed count K |
| Labels | homotopy class of every path |
| Diversity | several RRT seeds per scene → different homotopy classes |
| Size | development: ~5,000 paths; final: tens of thousands |
| Split | training, validation, test and OOD sets, split **by scene** |
| Versioning | each dataset has a manifest (content hash, generator config, git commit); every run records the dataset version it used |

**In-distribution vs. OOD scenes.** Exact ranges are stored in `configs/scenes/train.yaml` and in the configs of the two OOD sets, `configs/scenes/ood.yaml` ("OOD size and yaw") and `configs/scenes/ood_place.yaml` ("OOD place"); the joint ranges for A and B are stored in `configs/robots/ur5e.yaml`. OOD scenes differ from training only in the box, each set in one respect: "OOD size and yaw" has boxes larger in every extent and turned further from facing the base, at the places of training; "OOD place" has the boxes of training, placed nearer to A or to B than in training. The box ranges were confirmed by the owner (`docs/DECISIONS.md`, 2026-11-30); the place on the direct path and the two OOD sets were set by the owner after the place survey of phase 3 (`docs/DECISIONS.md`, 2026-12-04):

| Parameter | Training, validation, test | OOD size and yaw | OOD place |
| --- | --- | --- | --- |
| Number of obstacles | 1 | 1 | 1 |
| Box width × height | 0.20–0.50 m × 0.20–0.50 m | 0.50–0.70 m × 0.50–0.70 m | as training |
| Box thickness | 0.02–0.10 m | 0.10–0.20 m | as training |
| Box yaw (relative to facing the base from the tool position on the path) | ±30° | ±30°–60° | as training |
| Place on the direct path (0 = A, 1 = B) | 0.2–0.8 | 0.2–0.8 | 0.1–0.2 or 0.8–0.9 |
| Box center from the tool position on the path | within half of each half extent | same | same |
| Joint ranges for A and B | base any direction, shoulder lift −90° to 0°, elbow 0° to 150°, wrists ±90° | same | same |

Until phase 3, step 7, the box was placed at the middle of the direct path (0.5; `configs/scenes/train_middle.yaml`) and the one OOD set at 0.20–0.35 or 0.65–0.80; the datasets and runs made with those scenes stay as the record.

Results of this project hold for scenes of this type, in which the obstacle is placed on the direct path between start and goal. Solvability and the spread over the homotopy classes are measured by scene surveys before a dataset is generated (`docs/PROGRESS.md`, "Scene surveys"); scenes that remain unsolved without a proof stay in the sets and count as failures of every method.

## IL Models

The main model is a CVAE; MSE regression serves as a baseline that exposes the path-averaging problem.

**MSE (baseline).** A network `y = f(x)` is trained to minimize the mean squared error to the expert path. It is deterministic. When the expert passes an obstacle on the left in one scene and on the right in a similar one, the model returns the average of both paths, which goes through the obstacle. It demonstrates the problem and justifies the generative model.

**CVAE (main model).** Adds a latent variable `z` that encodes which of the possible paths to take.

- **Training:** the encoder maps the scene and the expert path to `z`; the decoder reconstructs the path from `x` and `z`. Loss = reconstruction error + β · KL divergence.
- **Inference:** the encoder is discarded, `z` is sampled from a standard normal distribution, and the decoder returns a path. Different `z` values yield different homotopy classes.
- **Risk:** posterior collapse (the decoder ignores `z` and all samples are identical). Mitigated by tuning β.

**Training:** PyTorch, Adam, normalized joint angles, fixed number of waypoints K. A model predicts the K − 2 inner waypoints of a path; its first and last waypoint are the start and the goal, copied from the input, so every path reaches the goal by construction. Validation tracks not only the loss but, above all, the fraction of collision-free paths, the path length relative to the expert path, and coverage of homotopy classes. The model is selected by validation success rate, not by loss: by the any-of-N success rate, the share of validation scenes with at least one successful path among N candidates, with N = 8 to start with (`docs/DECISIONS.md`, 2026-12-02, "The validation success rate").

**Tuning:** network size, learning rate, batch size, number of waypoints K, dimension of `z`, weight β, dataset size.

## IL-Hybrid

IL-Hybrid uses the learned path as a starting point and repairs colliding segments with a classical planner, combining the speed of IL with the reliability of RRT.

1. **Sampling:** the CVAE generates N candidate paths (different `z`).
2. **Check:** each path is checked densely (steps ≤ 0.5° per joint). The shortest collision-free candidate is used directly.
3. **Local repair:** otherwise, for each colliding segment, the last free waypoint before it and the first free waypoint after it are found, and RRT-Connect is run between them with a small time budget.
4. **Fallback:** if the repair fails, or the start or end of a segment is in collision, full RRT-Connect from A to B is run within the remaining time limit.
5. **Post-processing:** spline → TOPP-RA, as for the other methods.

Pure IL is the result of step 2 without repair (collision = failure), so evaluating both variants requires no extra work.

## Evaluation

The benchmark script is written together with the expert in phase 2 and reused for all methods. All methods are measured on the same scene sets and with the same time limits.

| Scene set | Size | Use |
| --- | --- | --- |
| Development test set | 1,000 scenes (`development_v2`; 200 before phase 3, step 7) | fast iteration during development |
| Final test set | ~1,000 scenes | final results and success criteria |
| OOD sets | "OOD size and yaw" and "OOD place", ~1,000 scenes each (their sizes are set with the final sets) | generalization, in the size and yaw of the box and in its place apart |

| Metric | RRT-Connect | IL | IL-Hybrid |
| --- | --- | --- | --- |
| Success rate (collision-free, goal reached) | ✓ | ✓ | ✓ |
| Planning time (mean, median, 95th percentile) | ✓ | ✓ | ✓ |
| Planning time by step | ✓ | ✓ | ✓ |
| Post-processing time (spline, TOPP-RA), apart from the planning time | ✓ | ✓ | ✓ |
| Path length in joint space | ✓ | ✓ | ✓ |
| Trajectory duration after TOPP-RA | ✓ | ✓ | ✓ |
| Minimum obstacle clearance | ✓ | ✓ | ✓ |
| Success rate on each OOD set | ✓ | ✓ | ✓ |
| Coverage of homotopy classes | | ✓ | ✓ |
| Frequency of local repairs and full fallbacks | | | ✓ |
| Fraction of the path repaired | | | ✓ |

Reported for information, not a criterion: the IL-Hybrid planning time against the RRT-Connect search time alone, without shortcut and prune. Shortcut and prune takes most of the planning time of RRT-Connect, so C2 compares IL-Hybrid largely with the shortening step.

**Timing protocol:**

- The CPU and GPU model, RAM, OS, and library versions are recorded with every evaluation run.
- RRT-Connect and the collision checks run single-threaded.
- IL inference is reported separately on CPU and on GPU; IL-Hybrid is reported on CPU, so it is directly comparable to RRT-Connect.
- The first queries (warm-up) are excluded from timing; times are wall-clock per query.
- A valid path that arrives after the time limit is a failure and is counted apart. A planner that raises an exception fails that query only; the exception is logged with its traceback, counted apart and stated prominently in the report.
- A run whose times are reported is made on a machine that does nothing else; the load of the machine is noted with the result.

**Ablations:**

- MSE vs. CVAE (demonstrating averaging through obstacles),
- dataset size (e.g. 1,000 / 10,000 / 50,000 paths),
- number of candidates N in IL-Hybrid.

**Statistics:** multiple training seeds, confidence intervals. Outputs are tables, plots, and video from MuJoCo. The final report states pass or fail for each criterion C1–C5.

## Phases and Time Estimate

The project has six phases, roughly 10–15 working days in total at full time with Claude Code (about 2–3 weeks; 4–6 weeks at half time). Each phase delivers a self-contained working result. Long runs (data generation, training, ablations) run overnight on all CPU cores.

| Phase | Content | Output | Time |
| --- | --- | --- | --- |
| 0. Setup | repository, `LICENSE`, CI, YAML config loader, `CLAUDE.md`, `docs/`, project-manager, movefree-code-review, reviewer | working skeleton with green CI | 0.5–1 day |
| 1. Scene and collision checker | UR5e from Menagerie, random scene generator (one box per scene), scene encoding, collision checker | valid scenes, configuration and segment checks | 1–2 days |
| 2. Expert, dataset and benchmark | RRT-Connect, shortcut/prune, homotopy labels, parallel dataset generation with manifest, spline + TOPP-RA, benchmark script; minimal visualization (scene rendering and replay, plot style, README assets) | versioned dataset, timed trajectories, baseline metrics, pictures of scenes and paths | 2–3 days |
| 3. IL models | MSE baseline, CVAE, training and tuning (small dataset first, then full) | trained CVAE, visualization of the MSE problem | 3–4 days |
| 4. IL-Hybrid | check, local RRT repair, full fallback | planner with the same interface as RRT | 2 days |
| 5. Evaluation | final runs of the three methods, ablations, plots, video, pass/fail against C1–C5 | results and demonstration | 2–3 days |

The main uncertainty is CVAE tuning (posterior collapse, coverage of homotopy classes), which can add 2–4 days. A buffer of about 20 % is recommended.

**Status:** see `docs/PROGRESS.md`.

## Tech Stack and Interface

- **Simulation:** `mujoco` (pinned to `==4.0.1`, the version that every stored result was made with), UR5e model from MuJoCo Menagerie
- **Time parametrization:** `toppra`
- **Learning:** PyTorch (`torch`, pinned to `==2.15.0`; CI installs its CPU-only build on Linux)
- **Configuration:** YAML (`PyYAML`) loaded into typed dataclasses
- **Numerics and visualization:** NumPy, SciPy, matplotlib, Pillow (the animation of the README), MuJoCo viewer
- **Quality:** Ruff, pytest, GitHub Actions CI

All three methods share the same interface:

```python
result = planner.plan(q_start, q_goal, scene, time_budget=5.0, seed=0)
# result.path, result.trajectory, result.status, result.planning_time,
# result.step_times, result.duration, result.min_clearance
```

The seed is an argument of every query, because every method draws random numbers (`docs/DECISIONS.md`, 2026-11-30).

## Licensing

- **MoveFree code:** Apache 2.0 (`LICENSE` and `NOTICE` in the repository root).
- **UR5e model:** BSD-style license (copyright ROS Industrial Consortium), kept in `third_party/` with its original `LICENSE` file and downloaded by a script rather than bundled into the repository.
