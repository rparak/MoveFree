# Project Status
Updated: 2026-11-30

## Current phase
Phase 2 – Expert, dataset and benchmark (in progress on the branch `phase-2-expert-dataset`; the scenes are confirmed, the planner with the shared interface and dataset generation exist, and the development dataset is generated and reported. The owner decides on that report, on the number of shortcut iterations and on the new look of the renders before the final dataset is generated)

## Phases
| Phase | Status | Note |
|---|---|---|
| 0. Setup | done | CI is green on ubuntu-latest and macos-latest for `main` at `82d8d61` |
| 1. Scene and collision checker | done | merged into `main` by pull request #1 (`d59985c`) |
| 2. Expert, dataset and benchmark | in progress | done: RRT-Connect, shortcut and prune, homotopy labels with over and under, run folders, scene survey and its analysis, the reachability test, the query-first scene generator with confirmed scenes, the planner with the shared interface, dataset generation with manifest and load-time selection, the development dataset, the measurement of the shortcut iterations, scene rendering and replay in the dark look, the plot style, the README assets script. Open: (1) the owner's decisions on the development dataset report, the number of shortcut iterations and the look of the renders; then the final dataset, the images of about 20 survey scenes and the first README GIF; (2) spline and TOPP-RA, the benchmark script; (3) every timed trajectory is checked densely against the velocity and acceleration limits; TOPP-RA uses the interpolation constraint discretization, a configurable gridpoint count and an optional safety margin on the limits, all set in `configs/planners/`; a unit test fails if a timed trajectory exceeds a limit |
| 3. IL models | pending | |
| 4. IL-Hybrid | pending | |
| 5. Evaluation | pending | final result plots and the GIF that compares the three methods stay here |

## Latest results (criteria in docs/PROJECT.md)
| ID | Measured | Run |
|---|---|---|
| C1 | – | |
| C2 | – | |
| C3 | – | |
| C4 | – | |

## Scene surveys (phase 2)

### Current design: query first, one box on the direct path
Scenes of `configs/scenes/train.yaml` and `configs/scenes/ood.yaml` with the box ranges that the owner confirmed. Raw RRT-Connect paths before shortcut and prune; 1,000 scenes (seeds 0–999) with 5 planner seeds each, no time limit, 20,000 samples per search. All four runs were made with commit `b07a313` from a clean tree. Every scene was solved either by all five seeds or by none. The shares are those of the 5,000 (train) and 4,940 (OOD) paths; a scene has one box, so the class of a path is its one label.

| Scene config | Queries solved | Scenes solved | Left | Right | Over | Under | Scenes with 2 or more classes | Run |
|---|---|---|---|---|---|---|---|---|
| train | 5,000 of 5,000 | 1,000 | 33.7 % | 35.9 % | 24.2 % | 6.1 % | 695 | `runs/2026-11-30_2030_survey_train` |
| OOD | 4,940 of 5,000 | 988 | 23.5 % | 26.6 % | 40.4 % | 9.4 % | 582 | `runs/2026-11-30_2031_survey_ood` |

Scenes by the number of different classes among their five paths:

| Scene config | 0 (unsolved) | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| train | 0 | 305 | 555 | 136 | 4 |
| OOD | 12 | 406 | 545 | 37 | 0 |

Scene generation: what the generator rejected on the way to the 1,000 scenes, summed over the seeds, and the time per scene. The surveys ran in parallel worker processes (10, a command-line setting that the runs do not store) next to other work on the machine, so the times are not benchmark timings. No seed was left without a scene.

| Scene config | Pairs blocked without the box | Boxes at the start or the goal (size drawn again) | Pairs without a fitting box | Pairs with a goal proven unreachable | Time per scene: mean / median / 95th percentile / maximum |
|---|---|---|---|---|---|
| train | 1,613 | 1,276 | 233 | 0 | 0.060 / 0.055 / 0.113 / 0.161 s |
| OOD | 2,825 | 6,183 | 1,195 | 22, in 22 scenes | 0.227 / 0.084 / 0.162 / 8.375 s |

Kept box sizes against their configured ranges (`runs/2026-11-30_2034_analysis_train`, `runs/2026-11-30_2034_analysis_ood`). "Uniform" is the mean that sizes drawn uniformly from the range have; the last column counts the scenes in five equal parts of the range, from the smallest sizes to the largest, where a uniform draw gives about 200 each (standard deviation about 13):

| Scene config | Extent | Range | Mean kept | Uniform | Scenes per fifth of the range |
|---|---|---|---|---|---|
| train | thickness | 0.02–0.10 m | 0.0595 m | 0.060 m | 226 / 176 / 199 / 188 / 211 |
| train | width | 0.20–0.50 m | 0.346 m | 0.350 m | 218 / 192 / 211 / 187 / 192 |
| train | height | 0.20–0.50 m | 0.348 m | 0.350 m | 198 / 228 / 181 / 199 / 194 |
| OOD | thickness | 0.10–0.20 m | 0.1476 m | 0.150 m | 226 / 209 / 197 / 178 / 190 |
| OOD | width | 0.50–0.70 m | 0.594 m | 0.600 m | 238 / 213 / 196 / 187 / 166 |
| OOD | height | 0.50–0.70 m | 0.600 m | 0.600 m | 208 / 187 / 194 / 210 / 201 |

- The skew from drawing only the size again shows in the means of the OOD boxes: the width is 6 mm below uniform (3.4 standard errors of the mean of 1,000 uniform draws; 238 scenes in the smallest fifth, 166 in the largest) and the thickness 2.4 mm (2.7 standard errors). The other four means are within 1.5 standard errors. Single fifths scatter more than that in the training scenes too (thickness 226 and 176), without a trend from small to large.
- No start or goal is closer to the box than the safety margin: the smallest clearance is 0.01003 m (train) and 0.01015 m (OOD).

The 12 OOD scenes that no planner seed solved, tested for a path of the first two joints alone (`runs/2026-11-30_2034_analysis_ood`). For all 12 the test found a way, to the goal configuration and to the goal pose a full turn away, so nothing is proven: they are unsolved within 20,000 samples, not shown to be unsolvable. `s` is the place of the box on the direct motion (0 = start, 1 = goal), the yaw is relative to facing the base:

| Scene seed | Box thickness × width × height | s | Yaw | Box center from the base axis |
|---|---|---|---|---|
| 151 | 0.105 × 0.569 × 0.607 m | 0.678 | 0.802 rad | 0.455 m |
| 162 | 0.148 × 0.518 × 0.506 m | 0.326 | 0.790 rad | 0.413 m |
| 290 | 0.180 × 0.648 × 0.564 m | 0.731 | 0.919 rad | 0.504 m |
| 399 | 0.157 × 0.594 × 0.537 m | 0.692 | −0.913 rad | 0.483 m |
| 538 | 0.101 × 0.628 × 0.503 m | 0.704 | 1.024 rad | 0.511 m |
| 569 | 0.121 × 0.696 × 0.676 m | 0.765 | −0.923 rad | 0.442 m |
| 624 | 0.171 × 0.558 × 0.531 m | 0.225 | 0.735 rad | 0.373 m |
| 713 | 0.179 × 0.520 × 0.523 m | 0.748 | −0.669 rad | 0.336 m |
| 728 | 0.105 × 0.641 × 0.556 m | 0.262 | 0.951 rad | 0.482 m |
| 857 | 0.156 × 0.679 × 0.546 m | 0.770 | −1.029 rad | 0.489 m |
| 946 | 0.179 × 0.660 × 0.578 m | 0.266 | 0.815 rad | 0.522 m |
| 982 | 0.121 × 0.622 × 0.527 m | 0.250 | 0.733 rad | 0.350 m |

- All 12 have their box 0.34–0.52 m from the base axis: 5 of the 55 OOD scenes with the box 0.30–0.45 m away are unsolved, 7 of the 344 at 0.45–0.60 m, and none of the 601 further out. Their boxes are not larger than the other OOD boxes: mean thickness × width × height 0.144 × 0.611 × 0.555 m against 0.148 × 0.594 × 0.601 m for the 988 solved scenes. 5 have the box nearer to the start, 7 nearer to the goal.
- The 12 scenes were searched again with 200,000 samples, ten times the limit of the survey, and 5 planner seeds each: none of the 60 queries found a path (`runs/2026-11-30_2150_long_search_ood_unsolved`, commit `b07a313`). They stay in the OOD set by the owner's decision.
- Scene 569 is drawn in `runs/2026-11-30_2222_example_renders_dark_ood/figures/scene_0569.png`: its goal configuration does not touch the box (the nearest mesh of the robot is 4.3 cm from it).

Figures of the two surveys, made by `scripts/make_readme_assets.py`: `docs/assets/survey_passage_shares.png` and `docs/assets/survey_distinct_classes.png` (each also as PDF).

### Superseded design: obstacles first
Every table in this subsection belongs to the earlier scene design (obstacles first, standing on the floor), which the owner replaced on 2026-11-30 (`docs/DECISIONS.md`, "Scenes are generated query first, with one box on the direct path"). The numbers say nothing about the scenes of today; they are the reason for the change. The scripts of today cannot read these runs; each is reproducible through the commit in its last column, which is the commit stored in the run.

Raw RRT-Connect paths before shortcut and prune; 1,000 scenes (seeds 0–999) with 5 planner seeds each, no time limit, 20,000 samples per search. The Left / Right / Over shares are the labels of the nearest obstacle; the class of a path is the tuple of labels over all obstacles, and the last count column gives the scenes with 2 or more distinct tuples. Every scene was solved either by all five seeds or by none.

| Scene config | Queries solved | Scenes solved | Left | Right | Over | Scenes with 2 or more classes | Run | Commit |
|---|---|---|---|---|---|---|---|---|
| train, 1 obstacle | 5,000 of 5,000 | 1,000 | 32.5 % | 33.6 % | 33.9 % | 368 | `runs/2026-11-30_1525_survey_train_1_obstacle` | `2a7def2` |
| train, 1–3 obstacles | 5,000 of 5,000 | 1,000 | 36.0 % | 35.7 % | 28.3 % | 417 | `runs/2026-11-30_1525_survey_train_1_to_3_obstacles` | `2a7def2` |
| OOD, 1 obstacle | 4,005 of 5,000 | 801 | 21.9 % | 21.9 % | 56.3 % | 293 | `runs/2026-11-30_1526_survey_ood_1_obstacle` | `2a7def2` |
| OOD, 1–3 obstacles | 3,555 of 5,000 | 711 | 20.7 % | 24.7 % | 54.6 % | 277 | `runs/2026-11-30_1730_survey_ood_1_to_3_obstacles` | `764bbae` |

OOD, 1 obstacle, by the distance of the plate from the base (`runs/2026-11-30_1749_analysis_ood_1_obstacle`, commit `d6f3c81`):

| Distance | Scenes | Solved | Left | Right | Over |
|---|---|---|---|---|---|
| 0.25–0.30 m | 175 | 83 (47.4 %) | 14.9 % | 21.0 % | 64.1 % |
| 0.30–0.35 m | 237 | 130 (54.9 %) | 19.7 % | 13.7 % | 66.6 % |
| 0.60–0.65 m | 299 | 299 (100 %) | 22.5 % | 19.1 % | 58.4 % |
| 0.65–0.70 m | 289 | 289 (100 %) | 24.2 % | 28.7 % | 47.1 % |

The unsolved scenes, tested for a path of the first two joints alone from start to goal (base and shoulder joint, which move the shoulder and the upper arm; cells of 1°). "No path exists" is a proof up to the exactness of the distances (`docs/DECISIONS.md`, 2026-11-30):

| Survey | Unsolved scenes | No path to the goal configuration exists | of these: goal pose connected a full turn away | Nothing proven | Run | Commit |
|---|---|---|---|---|---|---|
| OOD, 1 obstacle | 199 | 167 | 146 | 32 | `runs/2026-11-30_1749_analysis_ood_1_obstacle` | `d6f3c81` |
| OOD, 1–3 obstacles | 289 | 239 | 192 | 50 | `runs/2026-11-30_1802_analysis_ood_1_to_3_obstacles` | `d6f3c81` |

- All unsolved scenes have their nearest plate in the near range (0.25–0.35 m); in both surveys every scene of the far range (0.60–0.70 m) is solved.
- The 801 solved scenes of the 1-obstacle survey all pass the test, as they must.
- No start or goal is closer to an obstacle than the safety margin: the smallest clearance is 0.01003 m in both analyses.

## Development dataset (phase 2)
`data/2026-11-30_2246_development`, content hash `4de7d6377d38…`, generated with commit `902775e` from a clean tree by `scripts/generate_dataset.py --config configs/datasets/development.yaml --name development`: the 1,000 training scenes of the survey (seeds 0–999) with planner seeds 0–4, split by scene seed. Every query was solved, so the dataset holds 5,000 paths: 3,500 in `train` (scenes 0–699), 500 in `validation` (700–799) and 1,000 in `test`, the development test set (800–999). Generation took 222 s of wall-clock time with 10 worker processes; the summed planning time of the queries is 1,962 s (median 0.35 s per path, of which shortcut and prune takes about three quarters), the summed scene generation time 63 s.

After shortcut and prune, next to the raw search paths of the same queries, which are those of the training survey:

| Paths | Left | Right | Over | Under | Scenes with 1 / 2 / 3 / 4 classes | Scenes with 2 or more classes |
|---|---|---|---|---|---|---|
| after shortcut and prune (the dataset) | 33.2 % | 34.1 % | 26.7 % | 6.0 % | 347 / 531 / 119 / 3 | 653 |
| raw search paths | 33.7 % | 35.9 % | 24.2 % | 6.1 % | 305 / 555 / 136 / 4 | 695 |

Per split, after shortcut and prune:

| Split | Paths | Left | Right | Over | Under | Scenes with 1 / 2 / 3 / 4 classes |
|---|---|---|---|---|---|---|
| train | 3,500 | 32.5 % | 35.4 % | 26.4 % | 5.7 % | 239 / 381 / 78 / 2 |
| validation | 500 | 31.4 % | 33.8 % | 28.2 % | 6.6 % | 37 / 49 / 14 / 0 |
| test | 1,000 | 36.5 % | 29.9 % | 26.8 % | 6.8 % | 71 / 101 / 27 / 1 |

- Shortcut and prune changes the class of 486 of the 5,000 paths (9.7 %). Most changes end over the box (from the right 155, from the left 110) or leave it (over to left 79, over to right 63); a change from one side to the other happens 6 times.
- A path has 4 waypoints at the median (mean 4.25, at most 10), so every path fits into a target of K = 16 waypoints.
- The collision checker accepts the target of 4,966 paths (99.3 %). A target is the same curve as its path, but it is checked at other points along it. The other 34 come within 9.95–10.0 mm of the box there, against the safety margin of 10 mm (throwaway measurement at ten times finer steps): they graze the margin and do not touch the box.

## Shortcut iterations (phase 2)
`runs/2026-11-30_2303_shortcut_iterations` (commit `902775e`, clean tree, `scripts/measure_shortcut.py`): 200 training scenes (seeds 0–199) with planner seed 0, every raw search path shortened once per number of iterations, one query at a time. The length ratio is the length of the path divided by the straight line from start to goal, which the box blocks. The raw search paths have a median ratio of 1.671; the search takes 0.070 s at the median.

| Shortcut iterations | Length ratio: median | mean | 95th percentile | Time of the step: median | as a multiple of the search | Class changed |
|---|---|---|---|---|---|---|
| 0 (prune only) | 1.125 | 1.230 | 1.735 | 0.080 s | 1.1 | 9.5 % |
| 10 | 1.090 | 1.167 | 1.535 | 0.118 s | 1.7 | 10.5 % |
| 25 | 1.085 | 1.158 | 1.515 | 0.153 s | 2.2 | 11.0 % |
| 50 (the value today) | 1.069 | 1.137 | 1.474 | 0.225 s | 3.2 | 12.5 % |
| 100 | 1.065 | 1.128 | 1.457 | 0.332 s | 4.7 | 12.0 % |
| 200 | 1.062 | 1.122 | 1.442 | 0.565 s | 8.0 | 11.5 % |

- Proposal: keep 50. From 25 to 50 the paths get 1.4 % shorter at the median and 1.8 % in the mean for 0.07 s; from 50 to 100 they gain 0.4 % and 0.7 % for another 0.11 s.
- What the choice moves: the planning time of the RRT-Connect baseline, and with it C2. At 50 the median of the search plus the median of shortcut and prune is about 0.30 s, at 25 about 0.22 s, at 10 about 0.19 s. The owner decides.
- A first run of the same measurement, `runs/2026-11-30_2249_shortcut_iterations`, was started while documents in the work tree were being edited and records a modified tree; it gave the same path lengths and nearly the same times, and is not the run to cite.

## Renders
The four example scenes in the new look (`docs/DECISIONS.md`, 2026-11-30), made with commit `81bbb1a` from a clean tree: `runs/2026-11-30_2222_example_renders_dark_train/figures/` (training scenes 8 and 7, a path on the left and one under the box) and `runs/2026-11-30_2222_example_renders_dark_ood/figures/` (OOD scenes 388, the largest box, and 569, unsolved). The first look is in `runs/2026-11-30_2055_example_renders_*`. The same four scenes drawn by the Filament renderer in a time-boxed trial, with its script: `runs/2026-11-30_2245_filament_trial/` (`docs/BACKLOG.md`).

## Done in the last session
- The owner confirmed the scenes for the dataset; the size skew is recorded as measured and negligible (`docs/DECISIONS.md`).
- The 12 unsolved OOD scenes searched again with 200,000 samples: none solved.
- `movefree.planning.RRTConnectPlanner` behind the shared interface `plan(q_start, q_goal, scene, time_budget, seed=...)`, and `resample_path`, which keeps the waypoints of a path.
- `scripts/generate_dataset.py` and `movefree.learning.dataset`: every solved path with its label and seeds, a resumable query log, a manifest with content hash and statistics, and the selection of paths at load time (all, or one per class and scene). The worker pool and the query log of the surveys moved into `movefree.bench` and serve both.
- The development dataset and its report, and the measurement of the shortcut iterations; see the two sections above.
- New render look: dark scene, coral box, one green for every path, marks of the direction, automatic framing at 16:9, class colours as an option; the box is opaque. A time-boxed trial of the Filament renderer.
- `CLAUDE.md`: outputs also go to `docs/assets/`.
- Reviews by the reviewer agent after every increment. Findings that changed something: a generation that was killed while it wrote its arrays could not be resumed; a path with more waypoints than a target aborted a generation for good; nothing pinned that the solid robot is the start and the ghost the goal; the framing left out the marks of a path and the robot between two waypoints.

## Next step
- Owner: decide on the development dataset report (653 of 1,000 scenes with 2 or more classes after shortcut and prune, "under" at 6.0 %), confirm or change the number of shortcut iterations (proposal: keep 50), the split and the seed ranges of the final sets, K = 16 with targets that keep the waypoints of their path, and the seed argument of the planner interface (`docs/DECISIONS.md`).
- Owner: confirm or change the new look of the renders (the four example images). To look at a scene in the viewer: `mjpython scripts/replay.py --mode window --scene-seeds 8 --planner-seed 0`.
- After that: the final dataset; the images of about 20 survey scenes and the first README GIF. Neither is made before the owner's decisions.
- Then: spline and TOPP-RA with the limit check, the benchmark script. Playback and the drawn line switch to the timed spline when it exists.
- The experiments skill of `docs/PROJECT_STRUCTURE.md`, section 5, is due in this phase and not written yet.

## Known issues
- 12 of 1,000 OOD scenes are unsolved by RRT-Connect, also with 200,000 samples, without a proof that they cannot be solved; they stay in the set and count as failures of every method (`docs/DECISIONS.md`, 2026-11-30). All have the box near the base.
- Shortcut and prune changes the homotopy class of about one path in ten, mostly toward "over". The dataset is labelled after shortcut and prune; the raw labels are stored next to them.
- 34 of the 5,000 targets of the development dataset are not accepted by the collision checker, although their paths are: they come up to 0.05 mm closer to the box than the safety margin of 10 mm at points between the samples of the first check. None touches the box.
- "Under" is rare: 6 % of the paths, and 302 paths in the development dataset.
- The classic renderer draws hard shadow edges with visible steps, and the floor mirrors the path as well as the robot. The Filament renderer has smooth shadows but needs its own look (`docs/BACKLOG.md`).
- The rendering tests need a graphics context and are skipped on a machine without one; CI on Linux has none as it is set up, so the pictures are tested locally only. The scene composition (ghost, paths, marks, colours, framing) is tested everywhere, without drawing.
- The viewer window of `scripts/replay.py` was run under `mjpython` and closed without an error, also in the new look, but what it showed was not inspected; the offscreen images were. A window of another shape than 16:9 shows more or less at its sides than the framing assumes.
- The first image that a renderer draws differs from later ones; it is dropped, and images are compared with a small tolerance.
- A goal that is proven unreachable costs about as much to prove as measuring the whole grid of the reachability test, several seconds (22 OOD scenes; the slowest scene took 8.4 s); a reachable goal costs a few hundredths of a second.
- Shortcut and prune costs about three times the search at 50 iterations, so its iteration count moves C2; the value is measured in a stored run now and waits for the owner's decision.
- The planning and generation times stored in the survey runs and in the dataset were taken under parallel load and are not benchmark timings; the shortcut measurement ran one query at a time on an otherwise quiet machine, but is one run on one machine.
- `mj_geomDistance` is wrong for a capsule whose axis passes through a box; the checker has its own test for this pair of shapes (`docs/DECISIONS.md`, 2026-11-30). The checker refuses any other collision shape. Reporting the issue upstream is in `docs/BACKLOG.md`.
- Ad-hoc TOPP-RA runs (toppra 0.6.3, default settings) exceeded the acceleration limit by several percent, and the velocity limit slightly, between grid points; the resulting requirement is in the phase 2 row of the phase table.
- `runs/2026-11-30_1543_survey_ood_1_to_3_obstacles` is an unfinished run that was stopped by hand (marked `FAILED`). The stored runs of the earlier scene design cannot be read by the scripts of today; they are reproducible through the commits named in them.
- `scipy` is a dependency that the library does not import at present (the spline will); only a test uses it.
- `mujoco.rendering.filament.renderer` of MuJoCo 4.0.1 does not import on Python 3.11, which the project supports; nothing in the library uses it.
