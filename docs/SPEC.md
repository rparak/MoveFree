# MoveFree specification

This document describes the library, its methods, how they are evaluated, and every published result. The guides in the README show how to use it; the key decisions behind it are in [decisions/](decisions/README.md), the known issues in [KNOWN_ISSUES.md](KNOWN_ISSUES.md).

## Goal

MoveFree plans collision-free motions for a robot arm from a start configuration A to a goal configuration B. It learns from demonstrations of a classical planner (imitation learning). It compares three approaches: the classical planner RRT-Connect, a learned model alone, and a hybrid that checks the learned path and repairs it locally.

The main question: how much faster does a learned model plan than RRT-Connect, and what success rate does it keep? The answer of v1.0: MoveFree-IL-Hybrid (CVAE) solves every query of the final test that RRT-Connect solves, with a median planning time 16 times lower ([Results](#results)).

A second aim is the multimodality problem of imitation learning: a regression model averages paths that pass an obstacle on different sides, and a generative model (a CVAE) avoids it.

## Scope

| Item | Choice |
| --- | --- |
| Robot | UR5e (6 joints), model from MuJoCo Menagerie, no gripper |
| Simulator | MuJoCo 4.0.1 |
| Task | a motion from a random configuration A to B, sampled from restricted joint ranges, whose straight joint-space motion is free without the obstacle |
| Obstacle | one random box placed on the direct path, so that every scene needs a way around it; the box may float |
| Floor | the plane z = 0 under the robot base, a collision object in every scene |
| Scene state | read from MuJoCo (ground truth); no camera, no perception |
| Limits | joint position and velocity limits of the UR5e datasheet; acceleration 5.0 rad/s² from the official `ur_moveit_config`; the elbow limited to ±180° |

Out of scope: grippers and manipulation, moving obstacles, cameras, multiple robots, and a real robot. Robot and scene are set in configuration files (`configs/robots/`, `configs/scenes/`).

Units: angles in radians, lengths in meters, times in seconds.

## Reference

- **Package.** The library is the package `movefree` in `src/movefree/`. [AGENTS.md](../AGENTS.md) lists its subpackages, the scripts and the configs, and states the conventions: units, frames, quaternion order and joint order.
- **Public API.** `movefree.setup`, the planner interface below, the command lines of `scripts/` and the configs. [CONTRIBUTING.md](../CONTRIBUTING.md#stability-and-versions) states the versioning and deprecation policy.
- **Configs.** Every parameter is in `configs/`, listed in [configs/README.md](../configs/README.md). Each file names its schema, a dataclass of `movefree.config`.
- **Versions.** MuJoCo 4.0.1, toppra 0.6.3 and torch 2.15.0, pinned in `pyproject.toml`, and the UR5e model of MuJoCo Menagerie at commit `fb36886b3023db08c198264e1e9956ab202c3e3b`, fetched by `scripts/fetch_models.py` and checked file by file ([ADR 0010](decisions/0010-pinned-versions-and-robot-limits.md)).

**Interface.** Every planner has the same call:

```python
result = planner.plan(q_start, q_goal, scene, time_budget, seed=0)
# result.status, result.path, result.planning_time, result.step_times,
# result.trajectory, result.duration, result.min_clearance
```

The seed is a required argument of every query, because every method draws random numbers. `movefree.setup.load_setup()` builds the scenes and the planners from the configs of the repository ([examples/plan_scene.py](../examples/plan_scene.py)).

## Methods

Every method is tested on the same scenes, with the same planning time limit of 5 s, and hands its geometric path to the same post-processing.

| Method | What it does | Fails when |
| --- | --- | --- |
| RRT-Connect (baseline) | grows two trees from A and B in joint space until they meet, then shortcuts and prunes the path; no learning. It is also the expert of the dataset. | no path within the time limit |
| MoveFree-IL (MSE) | a network regresses one path from the scene | its one path collides |
| MoveFree-IL (CVAE) | a CVAE samples N = 16 paths in one pass; the shortest collision-free one is used | none of the N paths is free |
| MoveFree-IL-Hybrid (CVAE) | as MoveFree-IL (CVAE); when no candidate is free, a local RRT-Connect repairs the colliding stretches, and if that fails, a full RRT-Connect from A to B runs in the remaining time | the fallback finds no path within the time limit |

**Planning time** is the wall-clock time from the query to the geometric path:

- RRT-Connect: the search, then shortcut and prune;
- MoveFree-IL: sampling the candidates and checking them;
- MoveFree-IL-Hybrid: sampling, check, local repair and fallback.

The 5 s limit applies to this time. The post-processing (a spline with its recheck, then TOPP-RA) is the same step for every method; its time is measured and reported apart. Every method reports its planning time by step.

The learned methods generate the whole path at once, K = 16 waypoints in one forward pass, not step by step. Their first and last waypoints are A and B, copied from the input, so every path reaches the goal by construction.

## Expert pipeline and dataset

The expert is the same code as the RRT-Connect baseline, in two modes: dataset generation runs steps 1–3, planning and evaluation run steps 1–5.

1. **Scene generator.** The query comes first. A and B are sampled from restricted joint ranges, and their straight joint-space motion must be free in the scene without the box. The box is then placed on that motion: on the tool position at a sampled fraction of the way from A to B, shifted by a small random offset that keeps this point inside the box, with a random size and yaw. The direct motion collides with the box by construction, which is checked.
   - At A and B the robot keeps an endpoint clearance of 0.02 m from the floor, between its own links and from the box. A box that comes closer is resized; after a few sizes, another pair is drawn.
   - A pair whose goal is proven unreachable is rejected: the links moved by the first joints cannot pass the box, whatever the other joints do. A pair with no such proof is kept; scenes are never selected by whether RRT-Connect solves them.
2. **RRT-Connect** in joint space finds a collision-free path. It is seeded, so a query repeats.
3. **Shortcut and prune** remove detours and redundant waypoints, 50 shortcut iterations. Every segment is checked in steps of at most 0.5° per joint.
4. **A cubic spline** is fitted through the waypoints and rechecked in the same steps. Where it comes too close to the box, a waypoint is inserted and the spline is refitted.
5. **TOPP-RA** times the spline within the velocity and acceleration limits. The result is time-optimal along the given path, not globally. TOPP-RA holds the limits at its grid points only, so the post-processing plans for 98 % of the limits, checks the trajectory densely, and slows down a trajectory that still exceeds a limit.

**Safety margins.** The evaluation, the RRT-Connect baseline, and the repair and fallback of MoveFree-IL-Hybrid keep a margin of 0.01 m. The expert plans the dataset with 0.02 m, so that a model that copies a path with a small error still passes the evaluation.

**The collision checker** is one shared component, used by the expert, the spline recheck and every learned method. It runs on its own `MjData`, never on the data of a running simulation. It checks configurations and the segments between them, and measures the clearance to obstacles (`mj_geomDistance`). Robots and obstacles use capsules and boxes only; the checker refuses other shapes.

**Model input.** A scene is encoded as 39 numbers: A and B (6 joint angles each) and 3 obstacle slots, each with position (3), size (3), yaw as sin and cos, and a presence flag. Unused slots are zero and marked absent. Obstacles are sorted by the horizontal distance of their center from the robot base, so the same scene always gives the same input. A scene of v1.0 has one obstacle; the three slots keep the encoding fixed for scenes with more.

**Homotopy class.** The path of the tool center point (TCP) is labelled by how it passes the box relative to the A → B direction: left, right, over or under (a floating box can be passed below). The label measures the diversity of the dataset and the coverage of the CVAE samples.

**Scene sets.** The out-of-distribution (OOD) sets differ from training only in the box, each in one respect.

| Parameter | Training, validation, test | OOD size and yaw | OOD place |
| --- | --- | --- | --- |
| Box width × height | 0.20–0.50 m × 0.20–0.50 m | 0.50–0.70 m × 0.50–0.70 m | as training |
| Box thickness | 0.02–0.10 m | 0.10–0.20 m | as training |
| Box yaw, relative to facing the base | ±30° | ±30° to ±60° | as training |
| Place on the direct path (0 = A, 1 = B) | 0.2–0.8 | 0.2–0.8 | 0.1–0.2 or 0.8–0.9 |
| Box center from the tool position on the path | within half of each half extent | same | same |
| Joint ranges of A and B | base any direction, shoulder lift −90° to 0°, elbow 0° to 150°, wrists ±90° | same | same |

The ranges are in `configs/scenes/train.yaml`, `ood.yaml` and `ood_place.yaml`, and in `configs/robots/ur5e.yaml`.

| Set | Scene seeds | Scenes |
| --- | --- | --- |
| Training | 100000–119999 | 20,000 |
| Validation | 120000–120999 (selection on the lowest 300) | 1,000 |
| Final test | 121000–121999 | 1,000 |
| OOD size and yaw | 130000–130999 | 1,000 |
| OOD place | 140000–140999 | 1,000 |
| Examples | 900000 and up | as asked |

**Dataset.** The final dataset (`2026-12-06_0818_final`) holds the training, validation and test splits.

- The expert planned every scene with 20 planner seeds, and every path it found is kept, resampled to K = 16 waypoints after shortcut and prune.
- 22,000 scenes, 440,000 queries, 439,760 paths; 12 scenes have no path. The training split has 399,780 paths.
- Classes of the paths, all splits: left 34.8 %, right 34.1 %, over 26.0 %, under 5.1 %.
- Classes of the 399,780 paths of the training split, which the released models learned from: left 34.7 %, right 34.1 %, over 26.1 %, under 5.1 %. In 84 % of the training scenes the paths pass the box on at least two sides.
- Each dataset has a manifest with its content hash, generator config and git commit; every training run records the dataset it used.

## Models

**MoveFree-IL (MSE).** A network `y = f(x)` regresses the 14 inner waypoints of the expert path. It is deterministic. When the expert passes the box on the left in one scene and on the right in a similar one, the model returns their average, which goes through the box. It shows the problem that the generative model solves.

**MoveFree-IL (CVAE).** A conditional variational autoencoder adds a latent variable z that chooses among the possible paths.

- Training: the encoder maps the scene and the expert path to z; the decoder reconstructs the path from the scene and z. The loss is the reconstruction error plus β · KL divergence, with β = 0.1 reached after a warm-up of 13 epochs.
- Inference: the encoder is dropped, z is drawn from a standard normal distribution, and the decoder returns a path. Different z give paths on different sides of the box.
- Sizes: latent size 4, decoder 3 × 512 units, encoder 2 × 512 units.
- Every stored path of a scene is a training target, so a scene teaches every side the expert found.

**Training.** PyTorch, Adam with a learning rate of 1e-3, batch size 128, normalized joint angles, on the CPU. The CVAE trains 75 epochs, the MSE baseline 300. The resolved config of each released model is in `configs/training/final/`.

**Selection.** The model is selected by validation success, not by loss: the share of the 300 selection scenes in which at least one of 8 sampled paths is collision-free and reaches the goal (any of 8). It is measured every 3 epochs for the CVAE and every 12 for the MSE baseline, and not before the end of the KL warm-up. The released CVAE models were selected at epochs 48, 36 and 63 of 75 (seeds 0, 1 and 2), the MSE models at epochs 108, 144 and 12 of 300 (seeds 0, 1 and 2).

![Training of the seed-0 models: the training loss per epoch on the left, the validation success on the right, the selected epoch circled](assets/training_history_dark.png)

The training of the seed-0 models (`2026-12-06_1632_final_cvae_s0_base_s0` and `2026-12-06_1830_final_mse_s0_base_s0`). The training loss flattens while the validation success varies from pass to pass; the model is therefore selected by validation success, not by loss (the circles). The CVAE loss (reconstruction + KL) and the MSE loss are different quantities and not comparable: the lower CVAE curve does not mean a better model.

## MoveFree-IL-Hybrid

MoveFree-IL-Hybrid starts from the learned paths and repairs them with the classical planner.

1. **Sampling:** the CVAE generates N = 16 candidate paths in one pass.
2. **Check:** the candidates are checked in order of length, densely (steps of at most 0.5° per joint), until one is free. The shortest free candidate is used as it is.
3. **Local repair:** if none is free, the shortest candidate is repaired. For each colliding stretch, RRT-Connect searches a way from the last free waypoint before it to the first free waypoint after it, and the way is pruned, not shortcut. The stretches are repaired in the order of the path and share one budget of 0.05 s per query.
4. **Fallback:** if the repair fails, or the first or last waypoint of the candidate is not free, a full RRT-Connect from A to B, with shortcut and prune, runs within the time that is left.
5. **Post-processing:** spline and TOPP-RA, as for every method.

MoveFree-IL (CVAE) is step 2 without repair: a query with no free candidate fails. When a candidate passes, both methods return the same path.

## Success criteria

The criteria are judged on the final test set.

| ID | Criterion | Target |
| --- | --- | --- |
| C1 | Success rate of MoveFree-IL-Hybrid (CVAE) | at least 99 % of the success rate of RRT-Connect (baseline) |
| C2 | Planning time of MoveFree-IL-Hybrid (CVAE) | median at least 5 times lower than RRT-Connect (baseline) |
| C3 | Success rate of MoveFree-IL (CVAE) | at least 80 % of the queries, with the N candidates of the method (N = 16) |
| C4 | CVAE against MSE | the CVAE has a higher success rate and covers more homotopy classes |
| C5 | Reproducibility | every reported number can be regenerated from a stored config, seed and dataset version |

How they are judged:

- **C1 to C4** must pass for each of the three model seeds. C1 and C2 compare each model seed with the mean of RRT-Connect over its planner seeds p0, p1 and p2; C2 in the main runs and again in a repeat of the timed runs.
- **C3** on the method with its N = 16 candidates.
- **C4** at n = 1 on the test split of the dataset: the per-sample success of the CVAE against that of the MSE baseline, and the class coverage of their samples against the classes the expert found, from 8 samples per scene. The worst CVAE seed must beat the best MSE seed in both.
- **C5** in two parts: (a) every run of the report traces to its config, seed, dataset and commit; (b) a reproduction of 50 queries per method gives the same verdicts and the same paths, bit for bit. A query whose planning was cut by the clock in either run is exempt from the path comparison and listed.

## Evaluation protocol

**Scene sets.** The final test set and the two OOD sets, 1,000 scenes each. The validation and test splits of the dataset serve model selection and C4.

**Metrics.** For every method: the success rate (a collision-free path that reaches the goal within the time limit; the timed trajectory is judged and reported apart), the planning time (mean, median, 95th percentile) and its steps, the post-processing time, the path length in joint space, the trajectory duration and the smallest clearance. For the learned methods, the coverage of the homotopy classes; for MoveFree-IL-Hybrid, the share of repairs and fallbacks.

**A path is judged** by the shared checker at samples at most 0.5° apart per joint, with the 0.01 m margin. The timed trajectory is judged at the samples of its spline and must stay within the limits.

**Statistics.** Three model seeds (s0, s1, s2) for every learned method. RRT-Connect runs with three planner seeds (p0, p1, p2) on the final test and with p0 on the OOD sets. Success rates carry Wilson 95 % intervals. A result over seeds is the mean of the per-seed values, taken before rounding.

**Timing protocol.**

- The first 5 queries of a run are warm-up and are left out of the timing.
- Times are wall-clock per query. A valid path that arrives after the time limit is a failure, counted apart. A planner that raises an exception fails that query only; the exception is logged and counted apart.
- MoveFree-IL-Hybrid runs on the CPU, so it compares directly with RRT-Connect. The model inference is also timed on the GPU (Apple MPS), for information.
- A timed run starts only on a quiet machine: 75 s of pause before each run, and the run refuses to start while the 1-minute load average is above its limit (1.34 for the final-test runs, 1.48 for the OOD runs, 1.11 or 1.5 for the ablation runs). The load average at the start and the end is stored with the run.

**The machine of the published timings.** Every timed run stores its environment.

| Item | Value |
| --- | --- |
| Computer | MacBook Pro (16-inch, 2023), model identifier Mac14,10 |
| Chip | Apple M2 Pro, 12-core CPU (8 performance, 4 efficiency) |
| Memory | 16 GB |
| System | macOS 26.6.2, arm64 |
| Python | 3.11.2 |
| Library versions | mujoco 4.0.1, numpy 2.4.6, scipy 1.17.1, toppra 0.6.3, torch 2.15.0, PyYAML 6.0.4 |
| Threads | each run is one process; PyTorch runs on one thread (`torch_threads: 1` in the planner configs); the thread variables of the numerical libraries were not set |

## Results

All runs and numbers come from the final report, `runs/2026-12-11_1224_final_report`, which can be rebuilt from the release assets ([REPRODUCE.md](REPRODUCE.md)). Every run of the report was made with MuJoCo 4.0.1 and the UR5e model of MuJoCo Menagerie at commit `fb36886`. Results are compared only within these versions: another simulator or model version can change them.

### Verdicts

| Criterion | Verdict | Per seed |
| --- | --- | --- |
| C1 | pass | 100.0 % for s0, s1 and s2, 100.0 % of RRT-Connect |
| C2 | pass | 16.42×, 15.87×, 15.90×; in the repeat 16.47×, 15.80×, 15.95× |
| C3 | pass | 87.1 %, 85.3 %, 87.1 % |
| C4 | pass | per-sample success: worst CVAE 42.2 %, best MSE 17.6 %; class coverage: worst CVAE 52.7 %, best MSE 11.5 % |
| C5 | pass | every run traced; the reproduction repeats every verdict and every path |

### Success and planning time

The mean over the seeds; per-seed values and intervals are in the figure below and in the report.

| Method | Final test | OOD size and yaw | OOD place | Planning time, final test, median / p95 |
| --- | ---: | ---: | ---: | ---: |
| RRT-Connect (baseline) | 100.0 % | 99.1 % | 100.0 % | 280.2 / 590.4 ms |
| MoveFree-IL (MSE) | 16.0 % | | | 0.5 / 18.9 ms |
| MoveFree-IL (CVAE) | 86.5 % | 47.4 % | 69.0 % | 15.3 / 32.5 ms |
| MoveFree-IL-Hybrid (CVAE) | 100.0 % | 99.1 % | 100.0 % | 17.4 / 142.3 ms |

On the OOD sets the median planning time of MoveFree-IL-Hybrid (CVAE) is 43.0 ms (OOD size and yaw) and 23.2 ms (OOD place), against 412.5 ms and 344.1 ms for RRT-Connect; its 95th percentile is 740.2 ms and 371.4 ms, against 801.0 ms and 691.5 ms.

![The success rate of every run with its Wilson interval, one panel per scene set](assets/results_success_dark.png)

The success rate of every run, one panel per set; p is the planner seed, s the model seed, and the bars are Wilson 95 % intervals. On the OOD sets RRT-Connect ran once, with planner seed p0. On "OOD size and yaw" 9 scenes are solved by no method (seeds 130013, 130048, 130149, 130384, 130536, 130558, 130585, 130865 and 130904), also with 200,000 samples, though none is proven unsolvable. They count as failures of every method, so 99.1 % is the ceiling of that set.

![The share of the final-test queries planned within a given time, one curve per run](assets/results_planning_time_dark.png)

The share of the final-test queries whose planning ended within a given time, solved or not, one curve per model seed or planner seed.

### Where the planning time goes

![The mean time of each step per query, on a logarithmic axis, per method](assets/results_step_time_dark.png)

The mean time of each step per query on the final test, the mean of the three runs of each method. The mean of a planning step is taken over all timed queries, including those in which the step did not run; the post-processing over the solved queries. Repair (5.6 ms) and fallback (14.2 ms) are therefore not the time of one repair or one fallback: over the queries in which it ran, a repair took 41.8 ms on average (127, 147 and 128 queries of the three runs) and a fallback 274.8 ms (46, 56 and 51 queries).

| Step, final test, mean per query | RRT-Connect (baseline) | MoveFree-IL (CVAE) | MoveFree-IL-Hybrid (CVAE) |
| --- | ---: | ---: | ---: |
| Search | 69.2 ms | | |
| Shortcut and prune | 243.0 ms | | |
| Sampling | | 0.4 ms | 0.4 ms |
| Check | | 16.6 ms | 16.6 ms |
| Repair | | | 5.6 ms |
| Fallback | | | 14.2 ms |
| Post-processing | 35.1 ms | 25.7 ms | 27.7 ms |

Shortcut and prune takes most of the planning time of RRT-Connect, so C2 compares MoveFree-IL-Hybrid largely with that step. The candidates are checked on one core, one after another and shortest first; most of the time of a query goes into proving the chosen candidate free (about 15 ms at the median).

![The stage at which MoveFree-IL-Hybrid ended each query of the final test, per model seed](assets/results_stages_dark.png)

The stage at which MoveFree-IL-Hybrid (CVAE) ended each of the 1,000 final-test queries: a candidate passed, repaired, or fell back to full RRT-Connect. Shares of s0: 87.1 · 8.3 · 4.6 %; s1: 85.3 · 9.1 · 5.6 %; s2: 87.1 · 7.8 · 5.1 %. Each row is rounded by the largest-remainder method, so that it sums to exactly 100.0 %.

On the OOD sets the stages shift toward repair and fallback: on "OOD size and yaw" a candidate passed in 47.4 % of the queries, a repair ended 22.5 % and a fallback 30.1 %; on "OOD place" 69.0 %, 21.3 % and 9.6 % (the mean over the seeds, of all 1,000 queries).

### MSE against CVAE (C4)

On the test split of the dataset (the 1,000 scenes of the final test, with the paths of the expert), 8 samples per scene. Per-sample success is the share of single samples that pass, the success at n = 1; class coverage is the share of the classes the expert found that the 8 samples reach. The MSE model is deterministic, so its samples are one path.

| Model | Per-sample success | Class coverage |
| --- | --- | --- |
| CVAE s0, s1, s2 | 49.9 %, 43.2 %, 42.2 % | 57.2 %, 52.7 %, 53.6 % |
| MSE s0, s1, s2 | 15.3 %, 15.2 %, 17.6 % | 9.5 %, 9.6 %, 11.5 % |

With N = 16 candidates the CVAE covers 66.6 %, 60.9 % and 62.7 % of the classes the expert found (1,000 test scenes per seed). By class:

| Class | Coverage, s0 / s1 / s2 | Mean |
| --- | --- | --- |
| Left | 68.4 / 61.5 / 61.3 % | 63.7 % |
| Over | 66.6 / 60.3 / 62.5 % | 63.1 % |
| Right | 63.0 / 59.2 / 62.6 % | 61.6 % |
| Under | 24.7 / 13.9 / 19.1 % | 19.2 % |

"Under" is rare in the data (5.1 % of the paths) and rarely sampled.

### Ablations

**Number of candidates N** (final test, mean over the seeds):

| N | MoveFree-IL (CVAE) success | MoveFree-IL (CVAE) median | MoveFree-IL-Hybrid (CVAE) success | MoveFree-IL-Hybrid (CVAE) median / p95 |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 78.9 % | 14.4 ms | 100.0 % | 17.9 / 210.3 ms |
| 16 | 86.5 % | 15.3 ms | 100.0 % | 17.4 / 142.3 ms |
| 32 | 90.2 % | 16.1 ms | 100.0 % | 17.8 / 116.9 ms |
| 64 | 91.7 % | 17.9 ms | 100.0 % | 19.3 / 136.7 ms |

![Success rate and median planning time against the number of candidates N](assets/results_candidates_dark.png)

Success rate (left, with Wilson 95 % intervals) and median planning time (right) against N, one marker per model seed, the line through their mean. N = 16 is the setting of the method.

**Dataset size.** Models trained on 5,000, 10,000 and 20,000 training scenes (25, 50 and 100 % of the training split), three seeds each, on the final test:

| Training scenes | MoveFree-IL (CVAE) success | MoveFree-IL-Hybrid (CVAE) success | MoveFree-IL-Hybrid (CVAE) median |
| ---: | ---: | ---: | ---: |
| 5,000 | 75.6 % | 100.0 % | 20.4 ms |
| 10,000 | 83.2 % | 100.0 % | 18.4 ms |
| 20,000 | 86.5 % | 100.0 % | 17.4 ms |

![Success rate against the share of the training scenes](assets/results_training_scenes_dark.png)

Success rate against the share of the training scenes: 25 % is 5,000 scenes, 50 % is 10,000 and 100 % is 20,000. One marker per model seed, with its Wilson 95 % interval, and the line through their mean.

### Reproduction (C5(b))

| Method | Queries | Verdicts that differ | Clock cuts | Paths that differ without a cut |
| --- | ---: | ---: | --- | ---: |
| RRT-Connect (baseline) | 50 | 0 | none | 0 |
| MoveFree-IL (CVAE) | 50 | 0 | none | 0 |
| MoveFree-IL-Hybrid (CVAE) | 50 | 0 | 121005, 121016, 121033, 121041 | 0 |

### Inference of the model

16 candidates per call, models s0–s2: a median of 0.19 ms on the CPU and about 0.80 ms on the GPU (Apple MPS), whose paths differ from those of the CPU by at most 2.1e-6 rad. Every published planning time runs the model on the CPU.

### Path quality

From the stored paths and trajectories of the final runs, with no new planning (`runs/2026-12-13_0812_path_quality`). Methods are compared on paired queries: the scenes that every compared method solved, after the warm-up. Each value is the median or the 95th percentile of a pairing, then the mean over the three pairings (model seed s_i with planner seed p_i on the final test, s_i with p0 on the OOD sets).

The waypoint count shows the construction more than the quality: MoveFree-IL returns 16 waypoints by construction, RRT-Connect its waypoints after shortcut and prune.

**Three-way**, the queries all three methods solved. On them MoveFree-IL and MoveFree-IL-Hybrid return the same path and trajectory in every query.

| Set, paired queries | Method | Duration [s] | TCP length [m] | Joint length [rad] | Waypoints |
| --- | --- | --- | --- | --- | --- |
| Final test, 861 | RRT-Connect (baseline) | 1.75 / 2.44 | 1.696 / 3.324 | 4.15 / 6.21 | 4 / 6 |
| | MoveFree-IL (CVAE) | 1.71 / 2.34 | 1.614 / 3.217 | 3.92 / 5.86 | 16 / 16 |
| OOD size and yaw, 471 | RRT-Connect (baseline) | 2.04 / 2.75 | 2.209 / 3.458 | 5.01 / 7.29 | 4 / 6 |
| | MoveFree-IL (CVAE) | 2.00 / 2.53 | 2.129 / 3.361 | 4.64 / 6.43 | 16 / 16 |
| OOD place, 687 | RRT-Connect (baseline) | 1.97 / 2.71 | 2.166 / 3.684 | 4.70 / 6.97 | 4 / 6 |
| | MoveFree-IL (CVAE) | 1.91 / 2.51 | 2.033 / 3.511 | 4.37 / 6.28 | 16 / 16 |

Median / 95th percentile. MoveFree-IL-Hybrid (CVAE) has the same values as MoveFree-IL (CVAE) on these queries.

**Two-way**, RRT-Connect against MoveFree-IL-Hybrid on every query both solved:

| Set, paired queries | Method | Duration [s] | TCP length [m] | Joint length [rad] |
| --- | --- | --- | --- | --- |
| Final test, 995 | RRT-Connect (baseline) | 1.74 / 2.44 | 1.609 / 3.249 | 4.08 / 6.16 |
| | MoveFree-IL-Hybrid (CVAE) | 1.76 / 2.56 | 1.545 / 3.154 | 3.93 / 5.88 |
| OOD size and yaw, 986 | RRT-Connect (baseline) | 2.09 / 2.82 | 2.011 / 3.486 | 4.99 / 7.46 |
| | MoveFree-IL-Hybrid (CVAE) | 2.20 / 3.97 | 1.983 / 3.442 | 4.84 / 7.03 |
| OOD place, 995 | RRT-Connect (baseline) | 2.01 / 2.78 | 2.129 / 3.685 | 4.71 / 7.13 |
| | MoveFree-IL-Hybrid (CVAE) | 2.03 / 3.23 | 2.014 / 3.521 | 4.48 / 6.68 |

Two findings:

- On paths whose candidate passed, MoveFree-IL-Hybrid is as short and as fast as RRT-Connect: its medians are slightly lower on every set.
- Repaired paths take much longer to execute at a similar TCP length, because a repaired path is not pruned as a whole: on the final test 2.57 s against 1.65 s at the median, on "OOD size and yaw" 3.03 s against 2.00 s, on "OOD place" 2.63 s against 2.04 s, with a 95th percentile above 5 s on every set.

![Trajectory duration and TCP path length by the stage of MoveFree-IL-Hybrid, per set](assets/path_quality_dark.png)

Trajectory duration (top) and TCP path length (bottom) of RRT-Connect (baseline) and MoveFree-IL-Hybrid (CVAE), by the stage at which MoveFree-IL-Hybrid ended the query; marker: the median, bar: up to the 95th percentile. n is the number of paired queries of that stage, solved by both methods, after the warm-up, as the mean over the three pairings (s0 with p0, s1 with p1, s2 with p2 on the final test; s0, s1 and s2 with p0 on the OOD sets). Each value is the mean of the three pairings. Repaired paths take longer to execute at a similar TCP length, because the repaired path is not pruned as a whole. Pruning it is expected to close most of this gap; see [Future work](#future-work).

**End-to-end time**, from the query to the robot at the goal: planning + post-processing + trajectory duration. The total is summed per query, then its median and 95th percentile are taken, so the total is not the sum of the medians of its parts. Median / 95th percentile in seconds; same pairings as above.

Final test:

| Stage | Queries | Method | Planning | Post-processing | Duration | End to end |
| --- | ---: | --- | --- | --- | --- | --- |
| Candidate passed | 861 | RRT-Connect (baseline) | 0.293 / 0.610 | 0.032 / 0.056 | 1.75 / 2.44 | 2.08 / 3.07 |
| | | MoveFree-IL-Hybrid (CVAE) | 0.016 / 0.033 | 0.025 / 0.037 | 1.71 / 2.34 | 1.75 / 2.40 |
| Repaired | 83 | RRT-Connect (baseline) | 0.202 / 0.406 | 0.027 / 0.047 | 1.65 / 2.29 | 1.88 / 2.70 |
| | | MoveFree-IL-Hybrid (CVAE) | 0.045 / 0.064 | 0.035 / 0.091 | 2.57 / 5.28 | 2.66 / 5.41 |
| Fell back | 51 | RRT-Connect (baseline) | 0.263 / 0.499 | 0.031 / 0.082 | 1.90 / 2.60 | 2.18 / 3.05 |
| | | MoveFree-IL-Hybrid (CVAE) | 0.310 / 0.522 | 0.031 / 0.056 | 1.97 / 2.64 | 2.32 / 3.14 |
| All | 995 | RRT-Connect (baseline) | 0.280 / 0.590 | 0.032 / 0.056 | 1.74 / 2.44 | 2.06 / 3.06 |
| | | MoveFree-IL-Hybrid (CVAE) | 0.017 / 0.142 | 0.025 / 0.042 | 1.76 / 2.56 | 1.81 / 2.72 |

OOD size and yaw:

| Stage | Queries | Method | Planning | Post-processing | Duration | End to end |
| --- | ---: | --- | --- | --- | --- | --- |
| Candidate passed | 471 | RRT-Connect (baseline) | 0.428 / 0.771 | 0.039 / 0.061 | 2.04 / 2.75 | 2.53 / 3.50 |
| | | MoveFree-IL-Hybrid (CVAE) | 0.021 / 0.046 | 0.031 / 0.044 | 2.00 / 2.53 | 2.06 / 2.60 |
| Repaired | 223 | RRT-Connect (baseline) | 0.361 / 0.670 | 0.036 / 0.080 | 2.00 / 2.68 | 2.42 / 3.29 |
| | | MoveFree-IL-Hybrid (CVAE) | 0.054 / 0.068 | 0.038 / 0.113 | 3.03 / 5.45 | 3.15 / 5.57 |
| Fell back | 292 | RRT-Connect (baseline) | 0.433 / 0.874 | 0.041 / 0.096 | 2.25 / 3.09 | 2.73 / 3.87 |
| | | MoveFree-IL-Hybrid (CVAE) | 0.496 / 0.907 | 0.041 / 0.110 | 2.26 / 3.03 | 2.84 / 3.84 |
| All | 986 | RRT-Connect (baseline) | 0.410 / 0.779 | 0.039 / 0.075 | 2.09 / 2.82 | 2.55 / 3.56 |
| | | MoveFree-IL-Hybrid (CVAE) | 0.043 / 0.703 | 0.035 / 0.088 | 2.20 / 3.97 | 2.41 / 4.24 |

OOD place:

| Stage | Queries | Method | Planning | Post-processing | Duration | End to end |
| --- | ---: | --- | --- | --- | --- | --- |
| Candidate passed | 687 | RRT-Connect (baseline) | 0.347 / 0.686 | 0.038 / 0.083 | 1.97 / 2.71 | 2.35 / 3.41 |
| | | MoveFree-IL-Hybrid (CVAE) | 0.019 / 0.045 | 0.028 / 0.042 | 1.91 / 2.51 | 1.96 / 2.59 |
| Repaired | 212 | RRT-Connect (baseline) | 0.321 / 0.619 | 0.037 / 0.102 | 2.04 / 2.77 | 2.38 / 3.39 |
| | | MoveFree-IL-Hybrid (CVAE) | 0.049 / 0.072 | 0.035 / 0.099 | 2.63 / 5.12 | 2.72 / 5.24 |
| Fell back | 96 | RRT-Connect (baseline) | 0.379 / 0.820 | 0.041 / 0.079 | 2.20 / 3.14 | 2.64 / 3.98 |
| | | MoveFree-IL-Hybrid (CVAE) | 0.380 / 0.816 | 0.040 / 0.085 | 2.24 / 3.04 | 2.68 / 3.78 |
| All | 995 | RRT-Connect (baseline) | 0.344 / 0.692 | 0.038 / 0.088 | 2.01 / 2.78 | 2.39 / 3.47 |
| | | MoveFree-IL-Hybrid (CVAE) | 0.023 / 0.371 | 0.030 / 0.061 | 2.03 / 3.23 | 2.11 / 3.52 |

At the median MoveFree-IL-Hybrid reaches the goal sooner end to end on every set. The build of the collision model of the scene is not included, as in the planning time.

**Example scenes**, the scenes of the README animation (model s0, planner seed p0):

| Scene | Method | Passage | Stage | Planning [s] | Duration [s] | TCP length [m] | Joint length [rad] | Waypoints |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 121007, final test | RRT-Connect (baseline) | left | | 0.583 | 2.39 | 2.696 | 5.48 | 4 |
| | MoveFree-IL (CVAE) | left | | 0.021 | 2.03 | 2.892 | 4.87 | 16 |
| | MoveFree-IL-Hybrid (CVAE) | left | candidate passed | 0.021 | 2.03 | 2.892 | 4.87 | 16 |
| 121010, final test | RRT-Connect (baseline) | right | | 0.316 | 1.91 | 1.813 | 4.52 | 4 |
| | MoveFree-IL (CVAE) | right | | 0.013 | 1.54 | 1.815 | 3.75 | 16 |
| | MoveFree-IL-Hybrid (CVAE) | right | candidate passed | 0.012 | 1.54 | 1.815 | 3.75 | 16 |
| 121018, final test | RRT-Connect (baseline) | over | | 0.495 | 1.96 | 2.707 | 4.96 | 3 |
| | MoveFree-IL (CVAE) | over | | 0.020 | 1.97 | 2.701 | 4.88 | 16 |
| | MoveFree-IL-Hybrid (CVAE) | over | candidate passed | 0.020 | 1.97 | 2.701 | 4.88 | 16 |
| 121143, final test | RRT-Connect (baseline) | under | | 0.280 | 1.87 | 2.137 | 4.46 | 4 |
| | MoveFree-IL (CVAE) | under | | 0.016 | 1.87 | 2.063 | 4.17 | 16 |
| | MoveFree-IL-Hybrid (CVAE) | under | candidate passed | 0.016 | 1.87 | 2.063 | 4.17 | 16 |
| 130006, OOD size and yaw | RRT-Connect (baseline) | left | | 0.414 | 1.78 | 1.448 | 4.13 | 4 |
| | MoveFree-IL (CVAE) | | no free candidate | 0.003 | | | | |
| | MoveFree-IL-Hybrid (CVAE) | left | repaired | 0.057 | 2.97 | 1.965 | 4.42 | 15 |

## How the methods look

The candidates on both sides of the box, scene 121006 of the final test (the README image):

![One scene in four panels: the task, the single MSE path through the box, the 16 CVAE candidates on both sides of the box, and the shortest free candidate](assets/how_it_works_sides.png)

The candidates over the box, scene 121580 of the final test, a move that starts low near the floor:

![The same four panels for a scene whose chosen path passes over the box, seen from 12 degrees above](assets/how_it_works_over.jpg)

The two images read as a pair. In 121006 the 16 CVAE candidates pass the box on the left and on the right; in 121580 they pass it below and above, and the chosen path passes over the box, just above its top edge. In both, the single MoveFree-IL (MSE) path goes through the box (marked red inside it), and the last panel shows the shortest free candidate, which MoveFree-IL and MoveFree-IL-Hybrid both use.

![The three methods side by side on six scenes, the last frame of each](assets/methods_still.jpg)

The last frame of each scene of the README animation: RRT-Connect (baseline), MoveFree-IL (CVAE) and MoveFree-IL-Hybrid (CVAE) side by side.

## Visualization

- **Renders** come from the MuJoCo renderer, with a dark background (`#0b0f17`) and a muted blue-grey floor. The box is a neutral grey (`#9aa3ad`) with light edges, partly see-through in the four-panel images so that a path inside it shows. The TCP path is a line in the colour of its method, without waypoint markers: the 16 waypoints of the learned methods are a fixed output format. The robot at the goal is a light, see-through ghost.
- **Method colours**, in every figure and render: RRT-Connect (baseline) `#257de0`, MoveFree-IL `#f47230`, MoveFree-IL-Hybrid `#00b894`. On the dark background their contrast is 4.65, 6.66 and 7.57; every figure names the methods in a legend and gives each its own marker.
- **Figures** use Computer Modern text and come in a light and a dark style from the same numbers. The dark style matches the renders: dark background, light text and axes, thin lines and no grid; the light style keeps a faint horizontal grid. The stages of MoveFree-IL-Hybrid use a ramp of one hue, light to dark on the light style and dark to light on the dark one. This document uses the dark figures; the README shows the variant of the reader's colour scheme.
- **Replay.** `examples/plan_scene.py` and `scripts/replay.py` play a result in the MuJoCo viewer or save it as images, with the same look as the media of the README: the grey box, the path in the colour of its method, a ring at its start, a marker at its goal and the ghost. The config is `configs/viz/render.yaml`.

## Media

The media of the README and of this document were made once, from the named stored runs, by code that is not part of the library. That code is kept at the tag `v1.0.0-media`. To restore it:

```bash
git switch --detach v1.0.0-media
```

| File | Made from | At commit |
| --- | --- | --- |
| `hero.gif` | `runs/2026-12-13_0816_hero` | c7412a2 |
| `methods.gif`, `methods_still.jpg` | `runs/2026-12-13_1027_methods_animation` | a57953f |
| `how_it_works_sides.png`, `how_it_works_over.jpg` | `runs/2026-12-13_0816_how_it_works` | c7412a2 |
| `diagram.svg`, `diagram_dark.svg` | the diagram config of the media code, no run | ad5efde |
| `results_*_dark.png` and `results_planning_time.png` | `runs/2026-12-13_1211_results_figures`, from the final report, which also holds the light variants | 190faf7 |
| `training_history.png`, `training_history_dark.png` | read directly from the training runs `2026-12-06_1632_final_cvae_s0_base_s0` and `2026-12-06_1830_final_mse_s0_base_s0` | e6da958, the commit of the training runs |
| `path_quality_dark.png` and the path-quality tables | `runs/2026-12-13_0812_path_quality` | c7412a2 |

Every scene of the media was chosen by a stated rule from the stored final runs with model s0 and planner seed p0, not by eye.

- **The animation of the three methods:** for each homotopy class, the lowest final-test scene that all three methods solved and passed in that class (121007 left, 121010 right, 121018 over, 121143 under). Had no scene met this for a class, the rule would have asked only RRT-Connect and MoveFree-IL-Hybrid to pass in it, then RRT-Connect alone. It adds the lowest scene of "OOD size and yaw" that RRT-Connect solved, MoveFree-IL failed and MoveFree-IL-Hybrid repaired (130006). Scene 121006, in which RRT-Connect passes the box on the right and the learned methods on the left, was added from an earlier version of the animation.
- **The hero animation:** MoveFree-IL-Hybrid (CVAE) on the lowest scene of each slot.

  | Set | Scene | Stage | Planning time |
  | --- | --- | --- | ---: |
  | Final test | 121006 (left) | candidate passed | 11.9 ms |
  | Final test | 121010 (right) | candidate passed | 12.5 ms |
  | Final test | 121008 (over) | candidate passed | 12.2 ms |
  | Final test | 121143 (under) | candidate passed | 16.1 ms |
  | Final test | 121005 | repaired | 54.0 ms |
  | OOD size and yaw | 130005 | candidate passed | 20.5 ms |
  | OOD size and yaw | 130006 | repaired | 57.0 ms |
  | OOD place | 140005 | candidate passed | 25.5 ms |
  | OOD place | 140014 | fell back | 507.5 ms |

- **The four-panel images:** the MSE path goes through the box, the 16 CVAE candidates pass it in two classes or more, and the chosen candidate passed directly. 121006 is the lowest final-test scene that meets these conditions; it is seen from 35° above.
  For 121580 the rule asks in addition for a low start (TCP at most 0.3 m above the floor, tool within 45° of pointing down), start and goal on opposite sides of the box, a box slightly above the floor, and a chosen path over the box. No scene met it, so it was relaxed in a stated order: the tool angle to 60°, the height to 0.4 m, then the box height dropped. 121580 is the lowest scene at that last level; it is seen from 12° above, so that the path shows above the box.

## Future work

1. **Pruning the learned path.** Apply prune to the chosen candidate of MoveFree-IL and MoveFree-IL-Hybrid, as an option that is off by default. Measure the gain in path length and trajectory duration against the added planning time, on the final sets. The main expected gain is on repaired paths, which take longer to execute today.
2. **Parallel collision check.** Check the candidates, and the stretches of each candidate, on several cores, keeping the result of the check in order of length. Measure the gain in planning time against RRT-Connect given the same cores.

## Development

MoveFree was developed in phases; the git history up to the merge commit `17a6776` holds that record, and every stored run names the commit it was made from.

## Security considerations

MoveFree plans motions in simulation and drives no real robot. It reads files that a user gives it or downloads, and treats each as untrusted:

- **Configs and stored YAML** (the configs, and the `config.yaml` of stored runs and datasets) are read with a safe YAML loader, which builds no Python objects. The config loader also refuses duplicate keys.
- **Model checkpoints** are loaded with `torch.load(..., weights_only=True)`, which loads tensors and plain data but runs no code.
- **Release archives** are checked against the SHA-256 pinned in `configs/release/` before they are unpacked. An archive is unpacked only if every member is a plain file in a folder named like a run, with no absolute part, no `..` and no backslash, and lies inside `runs/`, also through links. A file that exists already is never overwritten, and a failed unpacking leaves nothing behind.

Vulnerabilities are reported privately, as the [Security Policy](https://github.com/rparak/.github/blob/main/SECURITY.md) describes.

## Licensing

- **MoveFree code and the released models:** Apache License 2.0 ([LICENSE](../LICENSE), [NOTICE](../NOTICE)).
- **UR5e model:** BSD 3-Clause license (copyright ROS Industrial Consortium), downloaded from MuJoCo Menagerie by `scripts/fetch_models.py` into `third_party/` with its original license file, not bundled.
