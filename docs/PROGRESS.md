# Project Status
Updated: 2026-11-30

## Current phase
Phase 2 – Expert, dataset and benchmark (in progress on the branch `phase-2-expert-dataset`; the surveys of the confirmed scenes are done and reported, minimal visualization exists, and the owner decides on the survey report and on the look of the rendered scenes before the dataset is generated)

## Phases
| Phase | Status | Note |
|---|---|---|
| 0. Setup | done | CI is green on ubuntu-latest and macos-latest for `main` at `82d8d61` |
| 1. Scene and collision checker | done | merged into `main` by pull request #1 (`d59985c`) |
| 2. Expert, dataset and benchmark | in progress | done: RRT-Connect, shortcut and prune, homotopy labels with over and under, run folders, scene survey and its analysis, the reachability test, the query-first scene generator with confirmed box ranges, the surveys of the new scenes, scene rendering and replay, the plot style, the README assets script. Open: (1) the owner's decisions on the survey report and on the look of the renders; then the images of about 20 survey scenes and the first README GIF; (2) the planner with the shared interface, the dataset with its homotopy distribution (measured again there, on shortened paths), spline and TOPP-RA, the benchmark script; (3) every timed trajectory is checked densely against the velocity and acceleration limits; TOPP-RA uses the interpolation constraint discretization, a configurable gridpoint count and an optional safety margin on the limits, all set in `configs/planners/`; a unit test fails if a timed trajectory exceeds a limit |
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
- Scene 569 is drawn in `runs/2026-11-30_2055_example_renders_ood/figures/scene_0569.png`.

Figures of the two surveys, made by `scripts/make_readme_assets.py`: `docs/assets/survey_passage_shares.png` and `docs/assets/survey_distinct_classes.png` (each also as PDF).

Example renders of the new scenes, made with commit `d24ee2e` from a clean tree: `runs/2026-11-30_2055_example_renders_train/figures/` (training scenes 8 and 7, a path on the left and one under the box) and `runs/2026-11-30_2055_example_renders_ood/figures/` (OOD scenes 388, the largest box, and 569, unsolved; with the raw search path).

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

## Done in the last session
- The owner confirmed the box ranges and accepted the size redraw, the offset and yaw definitions and the labelling of paths whose start or goal lies above the box (`docs/DECISIONS.md`).
- `scripts/analyze_survey.py` stores the box of every scene and where it was placed, the distribution of the kept box sizes against the configured ranges, and a list of the unsolved scenes; the scene generator reports the placement (`SceneGenerator.generate_with_placement`) without changing any scene.
- Train and OOD surveys of the new scenes with their analyses, as stored runs; see "Scene surveys". The surveys ran from a clean checkout of their commit while other work went on in the repository.
- Minimal visualization, brought forward into phase 2 by the owner: `movefree.viz` (scene rendering with a goal ghost, path and waypoints; planning for display; playback at constant joint-space speed) and `scripts/replay.py` (images, frame sequences, viewer window), configured by `configs/viz/render.yaml`. Four example renders are stored as runs.
- Plots in LaTeX style from one style file (`src/movefree/viz/movefree.mplstyle`, `movefree.viz.plots`), and `scripts/make_readme_assets.py`, which makes the README figures from the runs named in `configs/viz/readme_assets.yaml` and records their provenance in `docs/assets/assets.json`.
- Reviews by the reviewer agent after every increment. Findings that changed something: the placement test did not pin the yaw of the box; the tests did not assert what `scripts/replay.py` draws; an unsolved scene was drawn without a warning; a box size outside its range was silently left out of a histogram.

## Next step
- Owner: decide on the survey report (are the scenes good for the dataset: 69.5 % of the training scenes with 2 or more classes, "under" at 6.1 %, 12 unsolved OOD scenes) and confirm or change the look of the rendered scenes (the four example renders).
- After the look is confirmed: images of about 20 survey scenes (a few of each homotopy class, every unsolved OOD scene, the OOD scenes with the largest boxes), and the first README GIF of the UR5e moving around the box, through `scripts/make_readme_assets.py`. No dataset is generated before the owner's decision on the report.
- Then: the planner with the shared interface `plan(q_start, q_goal, scene, time_budget)` on top of the search and shortcut and prune; dataset generation with manifest, resampling to K waypoints and the query-log pattern of the survey; the homotopy distribution of the dataset; spline and TOPP-RA with the limit check; the benchmark script. Playback switches to the timed trajectory when it exists.
- Before the benchmark: measure the number of shortcut iterations again on the new scenes by a script into a stored run and fix it (`docs/DECISIONS.md`, 2026-11-30).
- The experiments skill of `docs/PROJECT_STRUCTURE.md`, section 5, is due in this phase and not written yet.

## Known issues
- Size skew: when a box touches the start or the goal, only its size is drawn again, so the kept box sizes are not uniform over their configured ranges but lean toward the sizes that fit. The owner accepted the redraw scheme as it is (`docs/DECISIONS.md`, 2026-11-30). Measured on the means: the OOD width is 6 mm and the OOD thickness 2.4 mm below uniform, and the other four means are within the noise of 1,000 scenes; see the table under "Scene surveys".
- 12 of 1,000 OOD scenes are unsolved by RRT-Connect within 20,000 samples without a proof that they cannot be solved; by `docs/PROJECT.md` they stay in the set and count as failures of every method. All have the box near the base.
- The homotopy shares are those of raw search paths with 5 planner seeds per scene; shortcut and prune can change a label, so the shares of the dataset are measured again when it exists.
- The rendering tests need a graphics context and are skipped on a machine without one; CI on Linux has none as it is set up, so the pictures are tested locally only. The scene composition (ghost, paths, colours) is tested everywhere, without drawing.
- The viewer window of `scripts/replay.py` was run under `mjpython` and closed without an error, but what it showed was not inspected; the offscreen images were.
- The first image that a renderer draws can differ from later ones by one of 255 levels in a few pixels (seen with a small floor texture), so images are compared with a tolerance.
- The fixed camera frames the reach of the robot; a large OOD box close to the camera can fill a large part of the picture.
- A goal that is proven unreachable costs about as much to prove as measuring the whole grid of the reachability test, several seconds (22 OOD scenes; the slowest scene took 8.4 s); a reachable goal costs a few hundredths of a second.
- Shortcut and prune costs several times the search itself, so its iteration count moves C2. The value of 50 comes from a throwaway measurement on the earlier scenes, not from a stored run.
- The planning and generation times stored in the survey runs were taken under parallel load and are not benchmark timings.
- `mj_geomDistance` is wrong for a capsule whose axis passes through a box; the checker has its own test for this pair of shapes (`docs/DECISIONS.md`, 2026-11-30). The checker refuses any other collision shape. Reporting the issue upstream is in `docs/BACKLOG.md`.
- Ad-hoc TOPP-RA runs (toppra 0.6.3, default settings) exceeded the acceleration limit by several percent, and the velocity limit slightly, between grid points; the resulting requirement is in the phase 2 row of the phase table.
- `runs/2026-11-30_1543_survey_ood_1_to_3_obstacles` is an unfinished run that was stopped by hand (marked `FAILED`). The stored runs of the earlier scene design cannot be read by the scripts of today; they are reproducible through the commits named in them.
- `scipy` is a dependency that the library does not import at present (the spline will); only a test uses it.
- `CLAUDE.md` says that outputs go only to `data/` and `runs/`; `docs/assets/` is an exception that the owner decided (`docs/DECISIONS.md`, 2026-11-30). `CLAUDE.md` was not changed; the wording is the owner's to update.
