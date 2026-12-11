# Project Status
Updated: 2026-12-11

## Current phase
Phase 5 – Evaluation: **done on 2026-12-11,** on the branch `phase-5-evaluation`, made from `main` at `9b1c5e7`; it goes to `main` by a pull request that the owner merges after CI is green. Its output exists: the final report `runs/2026-12-11_1224_final_report` passes C1 to C5 with every seed (see "Latest results" and "The final results (phase 5)"), with the figures of the results, the ablations of N, of the size of the training set and of the MSE model as a planner, the inference time, the training figure, the three methods side by side as a GIF and a video, and the README with its results. All planned work of the project is done; further work starts only from `docs/BACKLOG.md` by a decision.

Phase 4 – IL-Hybrid: **done on 2026-12-08** and merged into `main` by pull request #5 as `9b1c5e7`; CI on `main` passed (run 48005495683). Its output, a planner with the same interface as RRT-Connect, exists: pure IL and IL-Hybrid, measured by `scripts/evaluate.py`, with N = 16 and a repair budget of 0.05 s chosen on the validation scenes (see "The choice of N and the repair budget" and "The OOD dry run").

Phase 3 – IL models: **done on 2026-12-06** and merged into `main` by pull request #4 as `e81db89` on 2026-12-07; CI on `main` passed (run 47765483206). Its output, the trained CVAE and the picture of the MSE problem, exists: the final training of the CVAE and of the MSE baseline on the final dataset (see "The end of phase 3"). The final test split and the final OOD sets stay untouched until phase 5 (`docs/DECISIONS.md`, 2026-12-06).

The history of phase 3: started on 2026-12-02. The work was on the branch `phase-3-il-models`, made from `main` at `4f06258`. `main` already holds the first part of the phase: the owner merged pull request #3 on 2 December with the branch at `3f2f02d` (steps 1 and 2 and one WIP status commit), as the merge commit `8280a8f`. The rest of the phase reaches `main` through pull request #4, a draft that is merged only at the end of the phase (see "Pull requests of phase 3"). The owner answered the open questions of the phase on 2026-12-02 and set its plan of seven steps, one reviewed commit per step (see "Next step" and `docs/DECISIONS.md`, 2026-12-02). Steps 1 to 3 of the plan are done: the training config and the data tensors, the MSE baseline with `scripts/train.py`, and the validation metrics with the selection of the model by its paths. The owner accepted step 3 on 2026-12-03, after the MSE numbers on the validation set and the checks of the pipeline, which found no fault of it (see "Validation of the MSE baseline"), and gave the go-ahead for step 4, a measurement of the spread of the expert paths within a class, and step 5, the CVAE, up to its first stored run. Step 4, the picture of the MSE problem, is done: `scripts/render_mse_problem.py` with its stored run (see "The picture of the MSE problem"). The spread of the expert within a class is measured (see "The spread of the expert within a class"). Step 5, the CVAE, is implemented and has its first stored run (see "First stored run of the CVAE"); the owner accepted steps 4 and 5 on 2026-12-03 and confirmed its starting values as the starting point of the tuning. Step 6, the tuning, is done (2026-12-04, see "Tuning (phase 3, step 6)"): the owner set the defaults of both models after it, every stored path of a scene with beta 0.1 (`docs/DECISIONS.md`, 2026-12-04). Step 7, set by the owner on 2026-12-04, places the box along the whole direct motion instead of at its middle: after a survey of the place the owner set the place to 0.2–0.8 and replaced the OOD set by two, "OOD size and yaw" and "OOD place" (`docs/DECISIONS.md`, 2026-12-04). Step 7 is done (2026-12-05, see "The box along the whole direct motion (phase 3, step 7)"): the new development dataset `development_v2`, the measurement of paths per scene (k = 20), both encodings with the no-box control on it and on the two OOD development sets, and RRT-Connect on its development test and on both OOD sets. Item 8, the end of phase 3, is done (2026-12-06): the selection after the KL warm-up on 300 scenes, the learning curve over scenes with the MSE baseline, the decision for 20,000 training scenes, the final sets and the final training (see "The end of phase 3"). Phase 2 is done and merged into `main` by pull request #2 as `4f06258`.

## Phases
| Phase | Status | Note |
|---|---|---|
| 0. Setup | done | CI is green on ubuntu-latest and macos-latest for `main` at `82d8d61` |
| 1. Scene and collision checker | done | merged into `main` by pull request #1 (`d59985c`) |
| 2. Expert, dataset and benchmark | done | merged into `main` by pull request #2 (`4f06258`); CI passed on the merge commit, see "CI of the merge of phase 2". RRT-Connect, shortcut and prune, homotopy labels with over and under, run folders, scene survey and its analysis, the reachability test, the query-first scene generator with an endpoint clearance of 0.02 m, the planner with the shared interface, dataset generation with an expert margin of 0.02 m and targets made at load time, the spline with its recheck, TOPP-RA with the dense limit check (a unit test fails by itself if a timed trajectory exceeds a limit), the benchmark with its own judge, scene rendering and replay, the plot style, the README assets, the experiments skill. Stored: the surveys, the development dataset, the first evaluation run of RRT-Connect. All of it reviewed by the reviewer agent in increments |
| 3. IL models | done | branch `phase-3-il-models`; steps 1 and 2 are on `main` since the merge of pull request #3 (`8280a8f`), the rest follows through pull request #4, merged by the owner after CI is green. Training config, data module, torch pin; MSE baseline, training loop, checkpoint, `scripts/train.py`; validation metrics and model selection; the picture of the MSE problem; the CVAE; the tuning with the defaults after it; step 7, the box along the whole direct motion, with `development_v2`, the OOD development sets and `scripts/evaluate_model.py`; the selection after the KL warm-up on 300 scenes; the learning curve over scenes; the final dataset, the final OOD sets and the final training of both models. All of it reviewed by the reviewer agent |
| 4. IL-Hybrid | done | merged into `main` by pull request #5 (`9b1c5e7`). Done: CI by event; a trajectory judged at the samples of its spline; the load average with every evaluation run; pure IL as a planner (`movefree.hybrid.ILPlanner`); IL-Hybrid (`movefree.hybrid.ILHybridPlanner`); both learned methods in `scripts/evaluate.py` with `configs/evaluation/choice_validation.yaml`; the choice of N = 16 and a repair budget of 0.05 s; the OOD dry run |
| 5. Evaluation | done | branch `phase-5-evaluation` from `main` at `9b1c5e7`, to `main` by a pull request. The stored paths, the clock cut, the final configs, the coverage and the inference timing, the final report with its verdicts from named runs, the figures of the results, the display names, `scripts/replay.py --evaluation-run`, the README assets of the results; the runs of five chains on the final sets; C1 to C5 pass. Reviewed by the reviewer agent; its findings are fixed or listed under "Open points" |

## Latest results (criteria in docs/PROJECT.md)
| ID | Measured | Run |
|---|---|---|
| C1 | pass: MoveFree-IL-Hybrid (CVAE) solved 1,000 / 1,000 / 1,000 of the final test (models s0 / s1 / s2), 100.0 % of RRT-Connect, which solved 1,000 of 1,000 with each planner seed | `runs/2026-12-08_1306_final_test_il_hybrid_n16_b0p05_s0`, `runs/2026-12-08_1312_final_test_il_hybrid_n16_b0p05_s1`, `runs/2026-12-08_1317_final_test_il_hybrid_n16_b0p05_s2`; `runs/2026-12-08_1220_final_test_rrt_connect_p0`, `runs/2026-12-08_1230_final_test_rrt_connect_p1`, `runs/2026-12-08_1240_final_test_rrt_connect_p2`; verdict `runs/2026-12-11_1224_final_report` |
| C2 | pass: median planning time 17.1 / 17.7 / 17.6 ms against 280.2 ms, the mean of the medians of RRT-Connect (308.3, 267.3, 265.1 ms): 16.42 / 15.87 / 15.90 times lower; the repeat gives 16.47 / 15.80 / 15.95 | the runs of C1; repeat `runs/2026-12-08_1322_final_test_repeat_rrt_connect_p0` to `runs/2026-12-08_1404_final_test_repeat_il_hybrid_n16_b0p05_s2`; verdict `runs/2026-12-11_1224_final_report` |
| C3 | pass: MoveFree-IL (CVAE) with N = 16 solved 87.1 / 85.3 / 87.1 % of the final test (Wilson 95 %: 84.9–89.0, 83.0–87.4, 84.9–89.0) | `runs/2026-12-08_1250_final_test_il_n16_s0`, `runs/2026-12-08_1255_final_test_il_n16_s1`, `runs/2026-12-08_1302_final_test_il_n16_s2`; verdict `runs/2026-12-11_1224_final_report` |
| C4 | pass: on the test split of the final dataset, per-sample success CVAE 49.9 / 43.2 / 42.2 % against MSE 15.3 / 15.2 / 17.6 %, class coverage 57.2 / 52.7 / 53.6 % against 9.5 / 9.6 / 11.5 %; the worst CVAE beats the best MSE in both | `runs/2026-12-11_1106_c4_final_cvae_s0`, `runs/2026-12-11_1111_c4_final_cvae_s1`, `runs/2026-12-11_1115_c4_final_cvae_s2`, `runs/2026-12-11_1119_c4_final_mse_s0`, `runs/2026-12-11_1119_c4_final_mse_s1`, `runs/2026-12-11_1120_c4_final_mse_s2`; verdict `runs/2026-12-11_1224_final_report` |
| C5 | pass: (a) every run of the report is finished, from a clean tree at a commit in the history, and names its seed, and a model its training run and dataset; (b) three reproduction pairs on 50 scenes: no verdict differs, no path differs outside the 4 queries of MoveFree-IL-Hybrid with a clock cut | `runs/2026-12-11_0039_final_reproduction_rrt_connect_p0` to `runs/2026-12-11_0047_final_reproduction_repeat_il_hybrid_n16_b0p05_s0`; verdict `runs/2026-12-11_1224_final_report` |

## Scene surveys (phase 2)

### Current scenes: start and goal keep 0.02 m (option A)
Scenes of `configs/scenes/train.yaml` and `configs/scenes/ood.yaml` with `endpoint_clearance: 0.02`. Raw RRT-Connect paths before shortcut and prune, planned with the safety margin of the evaluation, 0.01 m; 1,000 scenes (seeds 0–999) with 5 planner seeds each, no time limit, 20,000 samples per search. All four runs were made with commit `666debc` from a clean tree. Every scene was solved either by all five seeds or by none; no seed was left without a scene.

| Scene config | Queries solved | Scenes solved | Left | Right | Over | Under | Scenes with 1 / 2 / 3 / 4 classes | Scenes with 2 or more classes | Run |
|---|---|---|---|---|---|---|---|---|---|
| train | 5,000 of 5,000 | 1,000 | 33.6 % | 36.1 % | 23.9 % | 6.4 % | 303 / 559 / 134 / 4 | 697 | `runs/2026-12-01_1510_survey_train` |
| OOD | 4,960 of 5,000 | 992 | 23.2 % | 27.3 % | 39.8 % | 9.7 % | 398 / 554 / 40 / 0 | 594 | `runs/2026-12-01_1510_survey_ood` |

| Scene config | Pairs blocked or too close without the box | Boxes too close to start or goal | Pairs given up after the box sizes | Pairs with a proven unreachable goal | Scene generation: median / 95th percentile / slowest | Search: median / 95th percentile |
|---|---|---|---|---|---|---|
| train | 1,798 | 1,361 | 252 | 0 | 0.071 s / 0.141 s / 0.23 s | 0.092 s / 0.232 s |
| OOD | 3,204 | 6,606 | 1,276 | 17 | 0.104 s / 0.222 s / 9.8 s | 0.178 s / 0.394 s |

- Kept box sizes against the configured ranges (`runs/2026-12-01_1513_analysis_train`, `runs/2026-12-01_1514_analysis_ood`): train thickness 0.0602 m (uniform 0.060), width 0.347 m (0.350), height 0.350 m (0.350); OOD thickness 0.1466 m (0.150), width 0.592 m (0.600), height 0.596 m (0.600). The OOD boxes are 3 to 8 mm smaller than uniform in the mean, a little more than before option A (width 6 mm): a larger box is more often too close to a start or a goal that must keep 0.02 m.
- The smallest distance of a start or a goal from its box is 20.03 mm (train) and 20.04 mm (OOD).
- 8 OOD scenes are unsolved by every seed: 24, 399, 569, 713, 728, 747, 857, 946. In all of them the first joints can reach the goal past the box (reachability: connected), so nothing proves them unsolvable. Their boxes are 0.11–0.18 m thick, 0.52–0.70 m wide and 0.52–0.68 m high, placed at s = 0.26–0.34 or 0.65–0.77 of the direct motion, 0.34–0.52 m from the base. They were searched with 20,000 samples per seed; the search with 200,000 samples (`runs/2026-11-30_2150_long_search_ood_unsolved`) was made for the 12 unsolved scenes before option A, of which 6 are among these 8 (24 and 747 are new). `runs/2026-12-01_1805_long_search_ood_unsolved` (commit `666debc`, clean tree) searched these 8 with 200,000 samples and 5 planner seeds: none of the 40 queries was solved. They stay in the set (`docs/DECISIONS.md`, 2026-12-01), so the OOD success rate of a method that solves what RRT-Connect solves is at most 99.2 % on seeds 0–999 (it was 98.8 %). The cap of the final OOD set will be that of its own seeds.
- The times were taken under parallel load and are not benchmark timings.
- Figures of the two surveys, made by `scripts/make_readme_assets.py` from these runs: `docs/assets/survey_passage_shares.png` and `docs/assets/survey_distinct_classes.png` (each also as PDF).
- Images of 23 survey scenes are in the survey runs, made with commit `6f1ecf1` (`scripts/replay.py --survey-run`, with the raw search path that the survey counted as a thin grey line): `runs/2026-12-01_1510_survey_train/figures/` holds two scenes per class of the drawn path (right 0 and 2, over 1 and 5, under 7 and 28, left 8 and 9); `runs/2026-12-01_1510_survey_ood/figures/` holds one per class (right 0, over 1, left 7, under 8), the 8 unsolved scenes and the three largest boxes (388, 630, 860).

### Before option A: start and goal at 0.01 m (superseded scenes)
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

## Development dataset (phase 2, current)
`data/2026-12-01_1514_development`, content hash `4f01d8f3a17b…`, generated with commit `666debc` from a clean tree by `scripts/generate_dataset.py --config configs/datasets/development.yaml --name development`: the 1,000 training scenes with option A (seeds 0–999) and planner seeds 0–4, the expert at a margin of 0.02 m, targets checked at K = 16 with the evaluation margin of 0.01 m. Generation took 235 s of wall-clock time with 12 worker processes.

| | Expert margin 0.02 m, scenes with option A |
|---|---|
| Queries solved | 5,000 of 5,000; no scene without a path |
| Left / right / over / under | 33.3 / 35.3 / 25.9 / 5.4 % (1,665 / 1,767 / 1,296 / 272 paths) |
| Raw search paths: left / right / over / under | 34.0 / 36.5 / 23.9 / 5.6 % |
| Scenes with 1 / 2 / 3 / 4 classes | 352 / 548 / 97 / 3 (648 with 2 or more) |
| Raw search paths: scenes with 1 / 2 / 3 / 4 classes | 307 / 588 / 101 / 4 |
| Class changed by shortcut and prune | 488 (9.8 %) |
| Path length [rad]: mean / median / 95th percentile | 4.055 / 3.957 / 6.027 |
| Length ratio to the straight line: mean / median / 95th percentile | 1.151 / 1.072 / 1.562 |
| Smallest clearance of a path [mm]: minimum / 5th percentile / median / 95th percentile | 20.00 / 20.03 / 20.69 / 26.43 |
| Smallest clearance of a target [mm]: minimum / 5th percentile / median / 95th percentile | 19.95 / 20.03 / 20.69 / 26.43 |
| Targets that pass the evaluation check at 0.01 m | 5,000 (100 %) |
| Waypoints per path: mean / median / most | 4.36 / 4 / 11 |
| Inner waypoints of a target, distance from even spacing: median / most | 0.015 / 0.196 |
| Paths in train / validation / test | 3,500 / 500 / 1,000 |
| Planning time per path under the load of the generation: median | 0.43 s |

The datasets below were made before option A and are superseded; they stay as they are.

## Development dataset before option A, old format (superseded)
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

## Development datasets before option A, and the expert margin experiment (superseded)
Both generated with commit `3256f71` from a clean tree, 1,000 scenes (seeds 0–999) with planner seeds 0–4, targets checked at K = 16 against the evaluation margin of 0.01 m:

- `data/2026-11-30_2352_development` (`configs/datasets/development.yaml`, content hash `40cab46246a6…`): the expert plans at 0.01 m. It stores waypoints, not targets, and holds the same paths and labels as `data/2026-11-30_2246_development` above, which stays as it is.
- `data/2026-11-30_2356_development_expert_margin` (`configs/datasets/development_expert_margin.yaml`, content hash `9b90906267a0…`): the expert plans at 0.02 m.

| | Expert margin 0.01 m | Expert margin 0.02 m |
|---|---|---|
| Queries solved | 5,000 of 5,000 | 4,590 of 5,000 (170 invalid start, 240 invalid goal) |
| Scenes without a path | 0 | 82 (all five queries of each) |
| Left / right / over / under | 33.2 / 34.1 / 26.7 / 6.0 % | 32.9 / 35.7 / 25.9 / 5.5 % |
| Paths per class | 1,659 / 1,706 / 1,333 / 302 | 1,511 / 1,639 / 1,189 / 251 |
| Scenes with 1 / 2 / 3 / 4 classes | 347 / 531 / 119 / 3 | 321 / 504 / 90 / 3 |
| Scenes with 2 or more classes | 653 | 597 |
| Raw search paths: scenes with 1 / 2 / 3 / 4 classes | 305 / 555 / 136 / 4 | 282 / 535 / 98 / 3 |
| Class changed by shortcut and prune | 486 (9.7 %) | 449 (9.8 %) |
| Path length [rad]: mean / median / 95th percentile | 4.041 / 3.937 / 6.066 | 4.080 / 3.985 / 6.047 |
| Length ratio to the straight line: mean / median / 95th percentile | 1.141 / 1.068 / 1.540 | 1.145 / 1.071 / 1.540 |
| Smallest clearance of a target [mm]: minimum / 5th percentile / median / 95th percentile | 9.95 / 10.03 / 10.71 / 16.40 | 19.95 / 20.03 / 20.71 / 26.66 |
| Targets that pass the evaluation check at 0.01 m | 4,966 (99.3 %) | 4,590 (100 %) |
| Waypoints per path: mean / median / most | 4.25 / 4 / 10 | 4.32 / 4 / 9 |
| Inner waypoints of a target, distance from even spacing: median / most | 0.014 / 0.198 | 0.015 / 0.185 |
| Paths in train / validation / test | 3,500 / 500 / 1,000 | 3,205 / 460 / 925 |
| Scenes without a path in train / validation / test | 0 / 0 / 0 | 59 / 8 / 15 |
| Generation, wall clock with 10 workers | 248 s | 232 s |
| Planning time per path under that load: median | 0.38 s | 0.39 s |

- On the 4,590 queries that both experts solve, 3,747 paths have the same class in both datasets, and the paths at 0.02 m are 1.4 % longer in the mean (throwaway comparison of the two datasets).
- The 82 scenes without a path are no failures of the search: their start or goal is closer than 0.02 m to something, so the expert refuses the query. Throwaway measurement on those scenes: at the start it is the box in 19 scenes, the floor in 12 and the robot itself in 3; at the goal the box in 21, the floor in 20 and the robot itself in 8 (one scene has both). The smallest distance is between 10.0 and 20.0 mm, 14.3 mm at the median.
- Option A, the scene generator asks for the expert margin at start and goal (simulated, nothing changed in the code): exactly those 82 of the 1,000 training scenes come out differently (17 keep start and goal and get another box size, 65 get another start and goal) and the other 918 stay as they are; of the 1,000 OOD scenes 125 come out differently (43 and 82). No seed is left without a scene. The surveys, the datasets and the OOD numbers would have to be made again.
- Option B, the expert margin holds on the inside of a path only and the evaluation margin at its ends (not built; measured on the paths of the 0.01 m expert in the 82 scenes): the path is closer than 0.02 m for a joint-space length of 0.00 rad at the median, 0.45 rad at the 95th percentile and 3.64 rad at most from the start, and 0.02, 0.51 and 2.43 rad before the goal, against a median path length of 3.83 rad; the median share of a path that is closer than 0.02 m is 0.24. It needs a margin that depends on the configuration in the checker and the planner, with at least one new parameter and its tests; the scenes stay as they are, and the dataset is generated again.
- The default is unchanged (expert margin = evaluation margin). The owner decides.

## Shortcut iterations (phase 2)
`runs/2026-11-30_2303_shortcut_iterations` (commit `902775e`, clean tree, `scripts/measure_shortcut.py`): 200 training scenes (seeds 0–199) with planner seed 0, every raw search path shortened once per number of iterations, one query at a time. The length ratio is the length of the path divided by the straight line from start to goal, which the box blocks. The raw search paths have a median ratio of 1.671; the search takes 0.070 s at the median.

| Shortcut iterations | Length ratio: median | mean | 95th percentile | Time of the step: median | as a multiple of the search | Class changed |
|---|---|---|---|---|---|---|
| 0 (prune only) | 1.125 | 1.230 | 1.735 | 0.080 s | 1.1 | 9.5 % |
| 10 | 1.090 | 1.167 | 1.535 | 0.118 s | 1.7 | 10.5 % |
| 25 | 1.085 | 1.158 | 1.515 | 0.153 s | 2.2 | 11.0 % |
| 50 (confirmed) | 1.069 | 1.137 | 1.474 | 0.225 s | 3.2 | 12.5 % |
| 100 | 1.065 | 1.128 | 1.457 | 0.332 s | 4.7 | 12.0 % |
| 200 | 1.062 | 1.122 | 1.442 | 0.565 s | 8.0 | 11.5 % |

- The owner decided to keep 50 (`docs/DECISIONS.md`, 2026-12-01). From 25 to 50 the paths get 1.4 % shorter at the median and 1.8 % in the mean for 0.07 s; from 50 to 100 they gain 0.4 % and 0.7 % for another 0.11 s.
- What the choice moves: the planning time of the RRT-Connect baseline, and with it C2. At 50 the median of the search plus the median of shortcut and prune is about 0.30 s, at 25 about 0.22 s, at 10 about 0.19 s.
- A first run of the same measurement, `runs/2026-11-30_2249_shortcut_iterations`, was started while documents in the work tree were being edited and records a modified tree; it gave the same path lengths and nearly the same times, and is not the run to cite.

## First evaluation run (phase 2)
`runs/2026-12-01_1723_evaluation_development_rrt_connect` (commit `6f1ecf1`, clean tree, `scripts/evaluate.py --config configs/evaluation/development.yaml`): RRT-Connect with the full pipeline on the development test set, the 200 training scenes with seeds 800–999, one query per scene with planner seed 0, a time limit of 5 s, the evaluation margin of 0.01 m. The first 5 queries (seeds 800–804) are left out of the timing statistics: the times of the table are over the other 195 queries; path length, waypoints, trajectory duration, clearances, the use of the limits and all counts are over all 200. This is the baseline; no criterion is measured by it alone.

| Metric | RRT-Connect |
|---|---|
| Success rate | 200 of 200 (100 %); none over the time limit, no planner error, no claimed path refused |
| Planning time (to the geometric path): mean / median / 95th percentile | 0.318 s / 0.289 s / 0.628 s |
| of it the search | 0.082 s / 0.072 s / 0.171 s |
| of it shortcut and prune | 0.236 s / 0.211 s / 0.489 s |
| Post-processing time: mean / median / 95th percentile | 0.036 s / 0.032 s / 0.063 s |
| of it the spline with its recheck | 0.031 s / 0.027 s / 0.057 s |
| of it TOPP-RA with its limit check | 0.005 s / 0.005 s / 0.006 s |
| Scene model build (not planning time): median | 0.001 s |
| Wall-clock time of the whole call of the planner: mean / median / 95th percentile | 0.364 s / 0.334 s / 0.687 s |
| Path length [rad]: mean / median / 95th percentile | 4.016 / 3.919 / 5.984 |
| Waypoints: mean / median | 4.32 / 4 |
| Trajectory duration: mean / median / 95th percentile | 1.80 s / 1.77 s / 2.42 s |
| Smallest clearance of the path [mm]: minimum / median / 95th percentile | 10.0 / 10.8 / 15.8 |
| Smallest clearance of the timed motion [mm]: minimum / median / 95th percentile | 10.0 / 14.3 / 31.8 |
| Timed trajectories | 200 of 200 paths; every spline was found, none had to be slowed down |
| Trajectories that pass the checks of the evaluation | 200 of 200: ends, collisions along the motion and the limits, each 200 |
| Largest use of the velocity / acceleration limits | 0.980 / 0.981 (TOPP-RA plans for 98 %) |

- The search time alone, the figure that the IL-Hybrid planning time is also compared with for information, is 0.072 s at the median; the median of shortcut and prune is 73 % of the median planning time.
- The run was made on the owner's Mac with other programs open (a load average of about 2.7 at its start, read once and not stored with the run); it is one run on one machine.

## First training run of the MSE baseline (phase 3, step 2)
`runs/2026-12-02_2051_train_mse_development` (commit `46e6db5`, clean tree, `scripts/train.py --config configs/training/mse.yaml --name train_mse_development`): the MSE baseline on `data/2026-12-01_1514_development` (content hash `4f01d8f3a17b…`, recorded in the run), K = 16, one path per homotopy class with the lowest planner seed, all 700 training scenes, seed 0, on the CPU with 8 threads. It is a test of the pipeline: it shows that the pipeline runs from the dataset to a stored model, and it measures no criterion. Its checkpoint has format 1, which the code since step 3 refuses, so it is readable only by the code of its commit, `46e6db5`; the owner accepted that on 2026-12-03, and the run stays as it is. The losses are mean squared errors in normalized units, and what they say about collisions is not known until the validation metrics of step 3 exist.

| | MSE baseline, starting values |
|---|---|
| Training / validation paths (scenes) | 1,220 (700) / 175 (100) |
| Network | 3 hidden layers of 512, 588,884 weights |
| Optimization | Adam, learning rate 1e-3, batches of 128, 300 epochs |
| Loss after epoch 1: training / validation | 0.752 / 0.400 |
| Loss of the stored model, epoch 300: training / validation | 0.0759 / 0.1395 |
| Lowest validation loss | 0.1271 after epoch 8 (training loss 0.1210) |
| Time to load and check the data / to train | 22.5 s / 7.1 s |

- The validation loss is lowest after 8 epochs and then rises while the training loss still falls. The stored model is the one after the last epoch, by the rule of step 2; step 3 replaces that by the selection on the any-of-N validation success rate.
- The losses are reproducible on this machine: the review of step 3 trained the same config again in memory and got all 300 training and validation losses equal to the stored ones.
- The times are from one run on a machine with other programs open (a load average of 2.3 at its start, read once and not stored with the run); they are not benchmark timings.

## Validation of the MSE baseline (phase 3, step 3)
All runs are from clean trees. Training: `runs/2026-12-02_2255_train_mse_development` (commit `cdad05c`; the same config as `runs/2026-12-02_2143_train_mse_development`, which holds the selected model only and stays as it is; the two runs have the same training, epoch for epoch). Analyses with the judge that checks the waypoints first (commit `f15b464`): `runs/2026-12-02_2324_analysis_mse_development` (the selected model, epoch 60) and `runs/2026-12-02_2324_analysis_mse_development_last_epoch` (epoch 300). Overfit check: `runs/2026-12-02_2256_overfit_mse_development` (commit `cdad05c`). The baseline returns one path per scene, so its any-of-8 rate is its per-sample rate. Intervals are Wilson intervals at 95 %. The numbers are those of the development dataset and measure no criterion; the selected rate on the validation scenes is the best of 30 passes and is optimistic, which its interval does not cover.

| Any-of-8 success | Selected model, epoch 60 | Model after the last epoch, 300 |
|---|---|---|
| Validation scenes | 11 of 100 = 11.0 % (6.3–18.6 %) | 9 of 100 = 9.0 % (4.8–16.2 %) |
| Validation, expert found one class / two or more | 6 of 34 = 17.6 % (8.3–33.5 %) / 5 of 66 = 7.6 % (3.3–16.5 %) | 5 of 34 = 14.7 % (6.4–30.1 %) / 4 of 66 = 6.1 % (2.4–14.6 %) |
| Training scenes | 102 of 700 = 14.6 % (12.2–17.4 %) | 270 of 700 = 38.6 % (35.0–42.2 %) |
| Training, expert found one class / two or more | 46 of 248 = 18.5 % (14.2–23.9 %) / 56 of 452 = 12.4 % (9.7–15.7 %) | 162 of 248 = 65.3 % (59.2–71.0 %) / 108 of 452 = 23.9 % (20.2–28.0 %) |
| Class coverage, validation | 0.083 (0.043–0.154) | 0.068 (0.033–0.135) |
| Covered: left / right / over / under (validation scenes where the expert found the class) | 1 of 53 / 1 of 60 / 9 of 47 / 0 of 15 | 1 of 53 / 1 of 60 / 7 of 47 / 0 of 15 |
| Class of the 100 validation paths: left / right / over / under | 14 / 7 / 62 / 17 | 14 / 10 / 63 / 13 |
| Length of a successful path against the shortest expert path of its class: median | 1.096 (11 scenes) | 1.064 (9 scenes) |

Across the 30 validation passes of the training the rate lies between 0.03 and 0.11 (mean 0.071).

Why the paths of the selected model fail on the validation scenes:

| | Selected model | Last epoch |
|---|---|---|
| Failed paths | 89 of 100 | 91 of 100 |
| By reason: box / floor / robot itself / joint limits / not finite | 89 / 0 / 0 / 0 / 0 | 91 / 0 / 0 / 0 / 0 |
| With a link whose axis passes through the box (depth not measured) | 76 | 71 |
| Without one: smallest distance to the box, minimum / median / maximum | 13 paths: −39 mm / −26 mm / −3 mm | 20 paths: −40 mm / −24 mm / +8 mm |
| of them not touching the box (0 to 10 mm) | 0 | 3 |
| Share of a failed path that is closer than the margin: median | 0.30 | 0.25 |

How far a path leaves the straight joint-space motion from start to goal (the largest distance of a waypoint from that segment), on the validation scenes; the 500 stored expert paths: median 0.60 rad (0.22 to 2.39 rad):

| | Selected model | Last epoch |
|---|---|---|
| Paths of the model: median (range) | 0.41 rad (0.15–1.09) | 0.45 rad (0.22–1.03) |
| Ratio to the mean of the expert paths of the scene: median, all / successful / failed | 0.65 / 0.83 / 0.63 | 0.74 / 0.94 / 0.73 |
| Paths that deviate less than every expert path of their scene | 52 of 100 (47 of the 89 failed) | 41 of 100 (38 of the 91 failed) |

Checks of the pipeline:

- **Overfit check:** the baseline learns 32 training scenes of one expert class by heart (32 paths, 2,000 epochs, training loss from 0.92 to 2.1e-14) and all 32 pass the validation on those scenes (89.3–100 %), from the first pass at epoch 250 on. This proves the output side: targets, the normalization of the joint angles there and back, the order of the waypoints, the assembly of a path and the scene of the validator. It does not prove that the model is given the box (the review learned the same 32 scenes with the obstacle slots emptied).
- **Inputs** (both analyses): the encoding that the network is given, turned back from float32, differs from the stored one by at most 1.6e-7 rad and 3.7e-8 m, with equal presence flags; with the box of another scene the path of the selected model moves by 0.58 rad at the median and by 0.14 rad at least, in every one of the 100 scenes.
- **The reading:** the failures are deep collisions with the box, not near misses; the model gives way about two thirds as far as the expert; it uses the box; and once it has learned its training data, the scenes in which the expert found one class succeed in 65 % and the others in 24 %. That is what a regression that averages the ways around the box gives. It still fails in 35 % of the one-class training scenes: the class that five planner seeds found in a scene is largely chance, so similar scenes go other ways, and the average of those is learned too.

Time of one validation pass on the 100 validation scenes (one run on a machine with other programs open, a load average of 2.3 at its start, read once and not stored; no benchmark timings):

| | With the judge of `f15b464` | Before (`runs/2026-12-02_2255_analysis_mse_development`) |
|---|---|---|
| Rebuilding the scenes: all / per scene | 0.106 s / 1.1 ms | 0.108 s / 1.1 ms |
| Sampling: per scene | 0.15 ms | 0.13 ms |
| Check of the judge: all / per path | 0.20 s / 2.0 ms | 0.61 s / 6.1 ms |
| Check of a successful path (11) / of a failed path (89) | 16.0 ms / 0.28 ms | 15.4 ms / 5.0 ms |
| Labelling: all / per path | 0.15 s / 1.5 ms | 0.14 s / 1.4 ms |
| Pass | 0.37 s | 0.77 s |

- A path that passes is checked from start to goal, 16 ms for K = 16 at 0.5° per joint; that is what a candidate check costs in phase 4. A failed path is refused at its first waypoint that is not free since `f15b464`, which most failed paths of the baseline have.
- The pass times of "A validation pass every 10 epochs" (`docs/DECISIONS.md`, 0.73 s and 8.2 s) were measured before that change; the entry now also names the 0.37 s of this table; the time of a pass with 8 samples is not measured with the new judge yet and is deferred to the first stored run of the CVAE.

The judge was changed after these models were trained; it changes no verdict: `runs/2026-12-02_2322_evaluation_development_rrt_connect_rejudged` (commit `f15b464`) plans the 200 queries of `runs/2026-12-01_1723_evaluation_development_rrt_connect` again and has the same paths (status, number of waypoints, path length, clearances and duration equal in all 200) and the same verdicts, the geometric ones and those that depend on the time limit; and the two analyses above equal `runs/2026-12-02_2255_analysis_mse_development` and `..._last_epoch`, made before the change, in everything but the times.

## The picture of the MSE problem (phase 3, step 4)
`runs/2026-12-03_0857_mse_problem_development` (commit `2f2ed00`, clean tree, `scripts/render_mse_problem.py --run runs/2026-12-02_2255_train_mse_development --name mse_problem_development`): the selected model of the MSE baseline (epoch 60) on the 100 validation scenes of the development dataset.

- **The scene:** validation scene 706, chosen by the owner's rule, which the run stores (`config.yaml`, `rule`): the stored expert paths include "left" and "right", the path of the model has a link whose axis passes through the box, and it is the lowest seed of the 23 scenes that qualify (706, 710, 712, 713, 717, 722, 724, 726, 729, 736, 741, 742, 743, 744, 753, 763, 764, 770, 774, 779, 793, 796, 797). The expert found exactly those two classes in it.
- **The picture,** `figures/scene_0706.png`: the expert path on the left (planner seed 1, blue) and on the right (planner seed 0, orange), the path of the model (green, with its 16 waypoints), the robot at the start, a see-through robot at the goal, and a see-through green robot at a configuration of the model's path with a link through the box, the middle one of 77 such samples of the dense check. The box is see-through. The path of the model fails at the box only; 17 % of it is closer than the margin; the labeller calls it "under".
- **Its deviation from the straight motion:** 0.39 rad for the model, against 0.42 and 0.63 rad for the two extremes of the stored expert paths of the scene (mean 0.51 rad): the model gives way less than every expert path there.
- **What the mean of the two ways is worth, measured on the expert alone:** of the 1,032 pairs of one stored expert path on the left and one on the right of a scene of the development dataset, the mean path is valid for 11 (1.1 %, 0.3–3.5 %); in the validation scenes for 0 of 105 (`runs/2026-12-03_0916_class_spread_development`, "The spread of the expert within a class"). The picture shows one such scene; the number says it is the rule.
- **The plot,** `figures/deviation.pdf` and `.png`: 93 of the 100 paths of the model leave the straight motion less than the expert does on average in their scene. That is no sign of averaged classes by itself: it holds for 33 of the 34 scenes in which the expert found one class as well as for 60 of the 66 in which it found two or more, which is why the plot has a panel for each. The median ratio to the mean of the expert is 0.65, and 52 paths stay below every expert path of their scene, as in the analysis run.
- The picture is not in the README; an asset of the README is made only by `scripts/make_readme_assets.py` from a stored run, on the owner's word.

## The spread of the expert within a class (phase 3, before step 5)
`runs/2026-12-03_0916_class_spread_development` (commit `e2c70d6`, clean tree, `scripts/measure_class_spread.py --name class_spread_development`): no model. Every pair of stored expert paths of a scene of the development dataset is averaged waypoint by waypoint, as targets of K = 16 waypoints, and the mean path is judged by the judge of the benchmark at 0.01 m. All 5,000 targets pass the check of a training run first. 10,000 pairs in 1,000 scenes. The share is that of the pairs; the cases of its Wilson interval (95 %) are scenes, counted by their weight, since the pairs of a scene share its paths; "per scene" is the mean over the scenes of the share of a scene.

| Pairs whose mean path is valid | Train (700 scenes) | Validation (100) | Test (200) | All splits |
|---|---|---|---|---|
| **Within one class** | 3,646 of 4,579 = 79.6 % (76.2–82.7) | 519 of 659 = 78.8 % (68.9–86.1) | 1,009 of 1,303 = 77.4 % (70.5–83.1) | 5,174 of 6,541 = 79.1 % (76.2–81.7) |
| per scene | 80.0 % (76.9–82.8) | 81.0 % (72.2–87.5) | 77.4 % (71.1–82.6) | 79.6 % (77.0–82.0) |
| left | 79.7 % (73.6–84.7) | 77.3 % (58.8–89.1) | 82.6 % (72.1–89.7) | 1,790 of 2,231 = 80.2 % (75.3–84.4) |
| right | 79.9 % (74.3–84.5) | 82.4 % (66.8–91.6) | 73.2 % (59.5–83.6) | 1,907 of 2,409 = 79.2 % (74.4–83.3) |
| over | 78.4 % (71.2–84.1) | 75.4 % (54.1–88.9) | 71.9 % (57.7–82.8) | 1,267 of 1,651 = 76.7 % (70.7–81.8) |
| under | 84.1 % (65.9–93.5) | 74.1 % (29.4–95.1); per scene 91.2 % | 89.4 % (52.4–98.5) | 210 of 250 = 84.0 % (69.3–92.4) |
| **Across classes** | 582 of 2,421 = 24.0 % (20.2–28.3) | 77 of 341 = 22.6 % (13.9–34.5) | 163 of 697 = 23.4 % (16.7–31.7) | 822 of 3,459 = 23.8 % (20.6–27.3) |
| left + right | 11 of 717 = 1.5 % | 0 of 105 | 0 of 210 | 11 of 1,032 = 1.1 % (0.3–3.5) |
| over + under | 0 of 24 | 0 of 8 | 0 of 11 | 0 of 43 (0–20.4) |
| left + over / over + right | 37.7 % / 40.3 % | 36.5 % / 42.7 % | 40.1 % / 41.7 % | 38.1 % (31.4–45.2) / 40.8 % (34.3–47.7) |
| left + under / right + under | 14.6 % / 17.9 % | 6.5 % / 25.9 % | 16.2 % / 8.5 % | 14.1 % (7.5–24.8) / 17.1 % (9.8–28.1) |

Why the means fail, and how far the paths of a pair are apart (all splits):

| | Within one class | Across classes |
|---|---|---|
| Failed means | 1,367 of 6,541 | 2,637 of 3,459 |
| By reason: box / floor / robot itself / joint limits | 1,367 / 0 / 0 / 0 | 2,637 / 0 / 0 / 0 |
| With a link whose axis passes through the box | 56 | 1,606 |
| Without one: smallest distance to the box, minimum / median / maximum | 1,311 means: −40 mm / +2 mm / +10 mm | 1,031 means: −40 mm / −9 mm / +10 mm |
| of them not touching the box (0 to 10 mm) | 761 | 311 |
| Share of a failed mean that is closer than the margin: median | 0.08 | 0.26 |
| Largest difference of one joint angle between the two paths: median (quartiles) | 0.46 rad (0.32–0.69) | 0.77 rad (0.58–1.01) |
| the same for pairs with a valid / a failed mean: median | 0.41 / 0.71 rad | 0.56 / 0.82 rad |
| Largest joint-space distance between two waypoints of the same number: median | 0.61 rad | 1.03 rad |

- **Within a class** about one mean in five is not a valid path, in every split and in every class within the intervals. These failures are shallow: 761 of the 1,311 that are measured do not touch the box and lie inside the margin of 0.01 m, the median is 2 mm away from it, and only 56 have a link through the box. Two paths of one class are 0.46 rad apart at the median, and those with a failed mean 0.71 rad.
- **Across classes** three means in four fail, and deeply: 1,606 of 2,637 have a link through the box. The mean of a path on the left and one on the right is practically never valid (11 of 1,032); the mean of one over the box and one beside it is valid in about four cases of ten.
- **What it bounds:** a model that tells the classes apart and then regresses within a class averages paths of this kind. If its decoded path were the mean of two expert paths of the class, about 79 % would be valid; the mean of more than two paths is not measured here and may be valid less often. A decoder gets beyond that only as far as z also tells apart the paths within a class.
- The small classes show why both shares are given: "under" on the validation split has 27 pairs in 8 scenes, 10 of them and all 7 failures in one scene, so 74.1 % of its pairs are valid but 91.2 % per scene.
- The test split is measured too ("per split"); nothing is fitted to it, but its numbers are known when the CVAE is tuned. The owner confirmed that on 2026-12-03.

## First stored run of the CVAE (phase 3, step 5)
All runs are from clean trees at commit `c79c6db`. Training: `runs/2026-12-03_0946_train_cvae_development` (`scripts/train.py --config configs/training/cvae.yaml --name train_cvae_development`). Analyses: `runs/2026-12-03_0949_analysis_cvae_development` (the selected model, epoch 280) and `runs/2026-12-03_0950_analysis_cvae_development_last_epoch` (epoch 300). The CVAE has the starting values of `configs/training/cvae.yaml`, which the session chose and the owner confirmed afterwards as the starting point of the tuning (`docs/DECISIONS.md`, 2026-12-03): latent size 4, encoder 2 × 512, beta 0.02 with a warm-up of 50 epochs; data, seed, decoder size (3 × 512), optimization and validation are those of the MSE baseline. Nothing is tuned. The numbers of the baseline are those of "Validation of the MSE baseline". Intervals are Wilson intervals at 95 %; the numbers are those of the development dataset and measure no criterion. Each selected rate on the validation scenes is the best of 30 passes and is optimistic, which its interval does not cover.

| Selected models, validation scenes | MSE baseline, epoch 60 | CVAE, epoch 280 |
|---|---|---|
| Success at n = 8 (any of 8) | 11 of 100 = 11.0 % (6.3–18.6 %) | 58 of 100 = 58.0 % (48.2–67.2 %) |
| Success at n = 1 (per sample) | 11.0 % (6.3–18.6 %) | 19.4 % (12.8–28.2 %) |
| Paths returned per scene | 1 | 8 |
| Any of 8, expert found one class / two or more | 6 of 34 = 17.6 % / 5 of 66 = 7.6 % | 18 of 34 = 52.9 % (36.7–68.5 %) / 40 of 66 = 60.6 % (48.5–71.5 %) |
| Class coverage | 0.083 (0.043–0.154) | 0.427 (0.334–0.525) |
| Covered: left / right / over / under | 1 of 53 / 1 of 60 / 9 of 47 / 0 of 15 | 26 of 53 / 18 of 60 / 24 of 47 / 1 of 15 |
| Successful of the samples of a class: left / right / over / under | 1 of 14 / 1 of 7 / 9 of 62 / 0 of 17 | 59 of 181 / 40 of 134 / 55 of 378 / 1 of 107 |
| Length of a successful path against the shortest expert path of its class: median | 1.096 (11 scenes) | 1.115 (58 scenes) |
| Across the 30 validation passes of the training: any of 8 | 0.03 to 0.11 (mean 0.071) | 0.30 to 0.58 (mean 0.470); 0.48 to 0.58 from epoch 200 on |
| **Training scenes:** any of 8 | 102 of 700 = 14.6 % (12.2–17.4 %) | 482 of 700 = 68.9 % (65.3–72.2 %) |
| Training scenes: per sample | 14.6 % | 24.9 % (21.8–28.2 %) |
| **Last epoch (300), validation:** any of 8 / per sample | 9 of 100 = 9.0 % (4.8–16.2 %) / 9.0 % | 56 of 100 = 56.0 % (46.2–65.3 %) / 18.0 % (11.7–26.7 %) |
| Last epoch, training scenes: any of 8 / per sample | 270 of 700 = 38.6 % / 38.6 % | 489 of 700 = 69.9 % (66.4–73.1 %) / 25.0 % |
| Weights | 588,884 | 921,180 (decoder 590,932; the encoder is used in training only) |

Why the paths fail and how far they give way, selected models, validation scenes:

| | MSE baseline | CVAE |
|---|---|---|
| Failed paths | 89 of 100 | 645 of 800 |
| By reason: box / floor / robot itself / joint limits / not finite | 89 / 0 / 0 / 0 / 0 | 645 / 1 / 0 / 0 / 0 (one path fails at the box and at the floor) |
| With a link whose axis passes through the box | 76 | 456 |
| Without one: smallest distance to the box, minimum / median / maximum | 13 paths: −39 / −26 / −3 mm | 189 paths: −40 / −17 / +10 mm |
| of them not touching the box (0 to 10 mm) | 0 | 36 |
| Deviation from the straight motion: median (expert 0.60 rad) | 0.41 rad | 0.66 rad |
| Ratio to the mean of the expert paths of the scene: median, all / successful / failed | 0.65 / 0.83 / 0.63 | 1.00 / 1.24 / 0.97 |
| Paths that deviate less than every expert path of their scene | 52 of 100 | 140 of 800 |

The check for posterior collapse (`latent` in the metrics of the analysis), selected model:

| | CVAE, epoch 280 |
|---|---|
| KL from the posterior to the prior by latent dimension, training paths (1,220) | 2.50 / 2.55 / 2.74 / 2.62 nats, total 10.42 |
| the same on the validation paths (175) | 2.46 / 2.48 / 2.75 / 2.56 nats, total 10.26 |
| Mean largest joint difference between two samples of a scene: median over the 100 scenes (range) | 0.62 rad (0.36–0.97) |
| the same between two stored expert paths of a scene | 0.60 rad (0.20–1.63) |
| Ratio of the two, scene by scene: median (range) | 1.08 (0.38–2.72) |
| Scenes whose 8 samples are one and the same path | 0 of 100 |
| Different classes among the 8 samples of a scene, successful or not: mean | 2.52 (1 class in 8 scenes, 2 in 45, 3 in 34, 4 in 13) |
| Different classes among the successful samples of a scene: mean | 0.74 (none in 42 scenes, 1 in 43, 2 in 14, 3 in 1) |
| Different classes among the stored expert paths of a scene: mean | 1.75 (1 in 34 scenes, 2 in 57, 3 in 9) |

- **No collapse.** All four latent dimensions carry about 2.5 nats each, the samples of a scene are as far apart as the paths of the expert at the median over the scenes (0.62 against 0.60 rad; scene by scene the ratio runs from 0.38 to 2.72), and in no scene are the 8 samples one and the same path. The encoding that the network is given is the stored one (within 1.6e-7 rad and 3.7e-8 m), and with the box of another scene a sample moves by 0.49 rad at the median, in every scene.
- **Any of 8 is five times the baseline; one sample is not clearly better.** At n = 1 the intervals overlap (19.4 %, 12.8–28.2, against 11.0 %, 6.3–18.6). Four samples of five fail, 456 of the 645 failures with a link through the box.
- **The samples are spread, but mostly not onto valid paths.** At the median their deviation from the straight motion is that of the expert (ratio 1.00, baseline 0.65), so the shrinking toward the straight motion is gone; but 140 of the 800 samples still deviate less than every expert path of their scene, and 456 of the 645 failures have a link through the box (baseline 76 of 89). A scene gets samples of 2.52 classes, counted with the failed samples, which are four of five; among the successful samples it is 0.74 classes against the 1.75 of the expert. "Under" is sampled 107 times and succeeds once. On the training scenes a sample from the prior succeeds in 24.9 %, although the decoder reproduces their paths with a mean squared error of 0.0022 in normalized units when z comes from the encoder (0.021 on the validation paths). **A hypothesis, not a measurement:** the posterior of a path is 10.4 nats from the prior on average, which says how much z tells about a path; if the posteriors of the paths together leave most of the prior uncovered, the prior mostly draws values of z that the decoder was not trained on. No stored number of this run measures that; the success of the decoder at the mean of the posterior, which the grid of step 6 reports, does.
- **Against the spread of the expert within a class:** the mean of two expert paths of one class is valid in 79 % ("The spread of the expert within a class"), which is no bound: the mean of more paths may be valid less often, and a decoder that tells the paths of a class apart can do better. The per-sample success of 19.4 % is far below it, so averaging within a class alone does not explain the failures. Whether the samples from the prior do is what the diagnostic of step 6 measures.
- **Scenes with several classes of the expert are not harder for the CVAE:** 60.6 % against 52.9 % any of 8, with intervals that overlap. For the baseline the difference on the validation scenes also lies within overlapping intervals (7.6 % against 17.6 %); it is clear only on its training scenes after the last epoch (23.9 % against 65.3 %).
- **Time** (one run on a machine with other programs open, a load average of 2.5 at its start, read once and not stored; no benchmark timings): loading and checking the data 22.8 s; the training loop 126.5 s, of which the 30 validation passes take 114.6 s, 3.8 s per pass of 800 paths, and the 300 epochs about 12 s. In the analysis a pass takes 4.2 s: rebuilding a scene 1.1 ms, sampling 8 paths 0.35 ms per scene, the check 3.7 ms per path (16.9 ms for a path that passes, 0.52 ms for one that fails), the labelling 1.5 ms per path.

## Tuning (phase 3, step 6)
Every run is from a clean tree at the commit named with it. Three seeds are given as their mean and, in round brackets, their range; a single run or measurement has its Wilson interval at 95 % in square brackets. The decoder at the mean of the posterior ("PM") is the mean over the scenes of the share of their reconstructed expert paths that pass, the measure that compares with the per-sample rate of samples from the prior. On the development dataset every rate on the validation scenes is that of the scenes that selected the model (the best of 30 passes, optimistic); on the large development dataset it is that of 900 held-out scenes. All numbers are development numbers and measure no criterion.

### Grid and three seeds, development dataset
Grid over beta {0.02, 0.1, 0.5, 2.0} and the latent size {2, 4}, one seed: `runs/2026-12-03_1100_grid_cvae` (`2da87d7`). Any of 8 lay between 51 % and 58 % for seven of the eight settings, with overlapping intervals (41 % for beta 2.0 with latent size 4). The repeats with three seeds, latent size 4: `runs/2026-12-03_1233_seeds_cvae` (`f9d4a50`); seed 0 reproduces the grid model in all three settings.

| Beta | Any of 8 | Per sample | Any of 64 | Per sample, training scenes | PM validation / training |
|---|---|---|---|---|---|
| 0.02 (starting values) | 57.3 % (56–58) | 19.2 % (18.6–19.5) | 81.7 % | 24.1 % | 27.5 / 65.3 % |
| 0.1 | 59.0 % (57–61) | 20.6 % (19.9–21.2) | 79.7 % | 27.0 % | 28.0 / 58.8 % |
| 0.5 | 59.7 % (57–62) | 22.2 % (18.9–24.7) | 78.3 % | 30.0 % | 24.2 / 46.1 % |

- The owner's reading (2026-12-03): "the grid does not close the gap, and the posterior-mean diagnostic shows why. With z from the encoder the decoder succeeds on about 28 % of validation paths against 59 to 65 % of training paths, so the limit is the decoder on unseen scenes, not the prior."
- Any of N for the starting values, mean of three seeds: 17 % at N = 1, 30 % at 2, 43 % at 4, 57 % at 8, 70 % at 16, 77 % at 32, 82 % at 64; checking up to the first success takes 11 ms at N = 8 and 18 ms at N = 64 (all 64: 222 ms), on a machine with other programs open.
- From beta 0.5 on latent dimensions collapse: at the end of training two of four carry 0.00 and 0.02 nats at 0.5 (total 1.6), and two are at zero at 2.0 (total 0.66) (`runs/2026-12-03_1307_analysis_grid_cvae_beta0p5_latent_size2_s0_last_epoch` and the three after it).
- The owner chose beta 0.1 with latent size 4 for the curves (`docs/DECISIONS.md`, 2026-12-03).

### Learning curve, development dataset
Beta 0.1, latent size 4, one path per class, three seeds: `runs/2026-12-03_1319_learning_curve_cvae` and `runs/2026-12-03_1350_learning_curve_mse` (`1bce94f`).

| Training scenes | CVAE any of 8 | CVAE per sample | CVAE any of 64 | CVAE PM, validation | MSE |
|---|---|---|---|---|---|
| 175 (25 %) | 54.7 % (48–63) | 19.1 % (18.1–19.9) | 77.0 % | 18.5 % | 15.0 % (13–18) |
| 350 (50 %) | 52.0 % (45–56) | 16.0 % (13.5–18.4) | 77.3 % | 18.6 % | 17.0 % (12–24) |
| 700 (100 %) | 59.0 % (57–61) | 20.6 % (19.9–21.2) | 79.7 % | 28.0 % | 12.3 % (10–16) |

On 100 validation scenes the curve shows no rise that the measurement can resolve, which led to the large development dataset.

### Shortcut iterations of the expert
200 training scenes, 5 planner seeds, margin 0.02 m: `data/2026-12-03_1356_shortcut_50`, `data/2026-12-03_1357_shortcut_200` and `data/2026-12-03_1359_shortcut_500` (`1bce94f`), measured by `runs/2026-12-03_1612_class_spread_shortcut_50`, `..._1615_class_spread_shortcut_200` and `..._1617_class_spread_shortcut_500` (`92c7bc8`).

| Shortcut iterations | 50 | 200 | 500 |
|---|---|---|---|
| Path length, median | 3.92 rad | 3.88 rad | 3.87 rad |
| Waypoints per path, mean (largest) | 4.3 (8) | 5.1 (11) | 6.0 (15) |
| Largest joint difference of two paths of a class, median | 0.46 rad | 0.46 rad | 0.47 rad |
| Mean of two paths of a class valid | 80.4 % [73.8–85.7] | 71.9 % [64.7–78.2] | 71.2 % [64.0–77.6] |
| Planning time per query, median | 0.38 s | 0.80 s | 1.67 s |

The expert keeps 50 iterations (`docs/DECISIONS.md`, 2026-12-01, "Shortcut iterations stay at 50").

### Three comparisons, development dataset
Beta 0.1, latent size 4, three seeds each: `runs/2026-12-03_1618_comparisons_cvae` (`92c7bc8`), against the 700-scene row of the curve.

| Setting | Any of 8 | Per sample | Any of 64 | Per sample, training scenes | PM validation / training |
|---|---|---|---|---|---|
| Joint angles, one path per class (reference) | 59.0 % (57–61) | 20.6 % (19.9–21.2) | 79.7 % | 27.0 % | 28.0 / 58.8 % |
| Offsets from the straight motion | 53.7 % (51–57) | 17.7 % (16.1–19.1) | 82.0 % | 21.4 % | 31.2 / 84.3 % |
| All paths | 60.7 % (60–61) | 23.7 % (20.4–25.5) | 80.0 % | 41.8 % | 28.5 / 70.0 % |
| Shortest path of a class | 60.3 % (57–64) | 21.3 % (17.9–23.9) | 79.3 % | 25.7 % | 24.7 / 45.0 % |

None differs from the reference on the validation scenes beyond the noise; "all paths" succeeds clearly more often on the training scenes. The losses of the offsets model are in other units and not comparable; its rates are.

### Box swap, development dataset
The selected model of the 700-scene curve, seed 0, shown the box of the next validation scene with the same draws of z and judged against the true box: `runs/2026-12-03_1706_analysis_box_swap_cvae` (`c0de604`). With the true box any of 8 is 57.0 % [47.2–66.3] and per sample 20.8 % [14.0–29.7]; with the other box 50.0 % [40.4–59.6] and 27.6 % [19.8–37.1]. Of the 800 samples 97 succeed with both boxes, 69 with the true box only, 124 with the other box only and 510 with neither. Every sample moves, the largest waypoint shift at the median by 0.44 rad (from 0.09 to 1.13), about as far as two samples of a scene are apart. The owner's reading: "The box-swap result supports the hypothesis: samples move with the box, but success does not depend on it being the right box."

### The large development dataset
`data/2026-12-03_1741_development_large`, generated from `be77c3f` (clean tree) in 4,409 s with 12 workers, not resumed (`configs/datasets/development_large.yaml`).

| | Large | Development (`data/2026-12-01_1514_development`) |
|---|---|---|
| Scenes (train / validation / test) | 21,000 (20,000 / 1,000 / –), seeds 10,000–30,999 | 1,000 (700 / 100 / 200), seeds 0–999 |
| Queries solved | 104,920 of 105,000; 16 training scenes without a path | 5,000 of 5,000 |
| Left / right / over / under | 33.9 / 33.5 / 26.7 / 5.9 % | 33.3 / 35.3 / 25.9 / 5.4 % |
| Classes per scene, mean | 1.78 | 1.75 |
| Targets that pass the generator's check at K = 16 | all, smallest clearance 0.0199 m | all, 0.0200 m |
| Training paths: one per class / all | 35,519 / 99,920 | 1,220 / 3,500 |

### Learning curve, large development dataset
`runs/2026-12-03_1929_large_curve_cvae`, `runs/2026-12-03_2257_large_curve_mse`, `runs/2026-12-03_2306_large_no_box_cvae` and `runs/2026-12-03_2339_large_all_paths_cvae` (`033ace9`). Beta 0.1, latent size 4, one path per class, 300 epochs at every size; selected on 100 validation scenes, reported on the other 900; training-scene rates on 700 training scenes.

| Training scenes | Per sample | Any of 8 | Any of 64 | PM validation / training | MSE |
|---|---|---|---|---|---|
| 700 | 27.7 % (25.4–30.5) | 63.3 % (61.3–65.1) | 83.0 % | 35.1 / 43.6 % | 19.8 % |
| 2,000 | 24.2 % (23.7–24.7) | 66.0 % (65.2–66.4) | 85.7 % | 34.7 / 53.1 % | 10.1 % |
| 7,000 | 30.1 % (28.9–30.8) | 70.9 % (70.4–71.3) | 88.7 % | 43.6 / 52.6 % | 18.7 % |
| 20,000 | 32.8 % (31.0–34.7) | 75.1 % (72.1–76.9) | 92.7 % | 45.3 / 54.7 % | 20.1 % |

Box swap at every size (true box, box of another scene, and the difference; any of 8 is lower with the other box in every seed at every size):

| Training scenes | Per sample: true / other / difference | Any of 8: true / other / difference |
|---|---|---|
| 700 | 27.7 / 30.4 / −2.7 | 63.3 / 57.9 / +5.4 |
| 2,000 | 24.2 / 26.1 / −1.9 | 66.0 / 55.8 / +10.2 |
| 7,000 | 30.1 / 28.6 / +1.6 | 70.9 / 55.5 / +15.3 |
| 20,000 | 32.8 / 27.5 / +5.3 | 75.1 / 51.7 / +23.4 |

The model trained without the box (`data.hide_obstacles`, one seed): at 700 scenes 25.0 % per sample, 62.3 % any of 8, 80.8 % any of 64; at 20,000 scenes 30.6 % [27.7–33.7], 72.0 % [69.0–74.8] and 90.3 %. For both, the box swap changes no path. "All paths" at 20,000 scenes, one seed: 41.7 % [38.5–44.9], 79.8 % [77.0–82.3] and 94.3 %.

- Per-sample success still rises from 7,000 to 20,000 scenes, by 2.7 points for nearly three times the data, with seed ranges that just do not overlap; any of 8 and any of 64 rise by about 4 points. The decoder at the mean of the posterior gains 1.7 points on the validation scenes. At 20,000 scenes it reaches 45.3 % on the validation scenes and only 54.7 % on the training scenes: the gap between the two is 9 points (31 on the development dataset, 28.0 against 58.8 %), and the model underfits its training scenes.
- The box-swap difference opens with data, from +5 to +23 points in any of 8: with more data the model uses the box more. The model without the box is about as far below the model with it at both sizes: 2.8 / 1.0 / 2.2 points at 700 scenes and 2.2 / 3.1 / 2.4 at 20,000 (per sample / any of 8 / any of 64).
- The MSE baseline stays at 10 to 20 % at every size.
- The owner accepted the curve with this reading and decided on the next batch (`docs/DECISIONS.md`, 2026-12-04).

### Equal gradient steps, a wider decoder, and the scene seen from the tool
20,000 training scenes, 900 held-out scenes: `runs/2026-12-04_0801_large_equal_steps_cvae`, `runs/2026-12-04_0835_large_all_paths_seeds_cvae` and `runs/2026-12-04_0941_large_all_paths_wide_cvae` (`1b3c3ac`), `runs/2026-12-04_1110_large_tool_frame_cvae` (`9b18f2d`).

| Model | Per sample | Any of 8 | Any of 64 | PM validation / training | Box swap difference, any of 8 / per sample |
|---|---|---|---|---|---|
| One path per class, 300 epochs (3 seeds, the curve) | 32.8 % (31.0–34.7) | 75.1 % (72.1–76.9) | 92.7 % | 45.3 / 54.7 % | +23.4 / +5.3 |
| One path per class, 843 epochs, the steps of "all paths" (seed 0) | 27.0 % [24.2–30.0] | 68.2 % | 90.3 % | 36.0 / 48.5 % | +20.7 / +3.3 |
| All paths, 300 epochs (3 seeds) | 41.6 % (41.0–42.0) | 79.8 % (79.6–80.0) | 94.0 % | 50.5 / 59.4 % | +30.6 / +13.7 |
| All paths, decoder 4 × 1024 (seed 0) | 37.4 % [34.3–40.6] | 75.3 % | 89.4 % | 47.8 / 57.1 % | +26.7 / +10.5 |
| `tool_frame`, one path per class, 300 epochs (3 seeds) | 33.1 % (31.2–36.3) | 77.1 % (75.3–78.0) | 93.3 % | 44.2 / 54.5 % | +38.6 / +13.2 |

- **"All paths" is better at equal gradient steps:** +14.6 points per sample against one path per class at about 234,000 steps (one seed), and +8.8 against one path per class at 300 epochs (three seeds, ranges that do not overlap). More steps on one path per class make it worse (32.8 % to 27.0 %), with a validation loss of 0.027 at its selected epoch against 0.020 at 300 epochs, and its rates on the training scenes fall too. The gain of "all paths" comes from the data, not from the length of the training.
- **The wider decoder does not help:** with 3.6 million weights instead of 0.92 million it is 4.1 points below "all paths" per sample, outside their seed range, and it does not fit the training scenes better (PM 57.1 % against 59.4 %), although its training loss is lower.
- **`tool_frame` does not raise success:** per sample, any of 64 and the decoder at the posterior mean are unchanged within the seed ranges; any of 8 is 2 points higher with overlapping ranges. It raises the box-swap difference clearly (+38.6 against +23.4 in any of 8, ranges that do not overlap), mostly through lower success with the box of another scene (any of 8: 38.5 % against 51.7 %, 13.2 of the 15.2 points; per sample 19.9 % against 27.5 %). Its gap to the model without the box is 2.5 / 5.1 / 2.9 points (per sample / any of 8 / any of 64) against 2.2 / 3.1 / 2.4 for the base encoding, within the noise of a control with one seed. On the large dataset the frame took its x axis from p_B − p_A in 19,983 of 19,984 training scenes and in all 1,000 validation scenes.
- One training step takes 3.7 ms with the decoder of 3 × 512 and 7.0 ms with 4 × 1024 (batches of 128, CPU, from the stored training times without the validation passes); an analysis at 20,000 training scenes takes 13 to 15 minutes. A training run of "all paths" over 300 epochs took 17 minutes, of one path per class 7.5 minutes.

### Findings of step 6
- Neither a wider decoder nor longer training raised success, although both lowered the training loss: the training loss and the judged success diverge. The validation loss did not fall (longer training raised it, from 0.020 to 0.027 at the selected epoch; with the wider decoder it stayed at 0.017). Only more distinct paths per scene helped (owner, 2026-12-04; a loss that accounts for the clearance to the box is in `docs/BACKLOG.md`).
- On scenes with the box at the middle of the direct motion the true box adds little: a model trained without the box is 1 to 3 points below the model with it, at 700 and at 20,000 scenes. The model does react to the box it is given: at 20,000 scenes the box of another scene costs it 23 points in any of 8 (on the development dataset only 7, with per sample even higher).
- The defaults of both models after step 6: every stored path of a scene, beta 0.1, latent size 4, decoder 3 × 512, 300 epochs, selection by any of 8 on the selection scenes; `tool_frame` stays a switch that is not the default (`docs/DECISIONS.md`, 2026-12-04).

## The box along the whole direct motion (phase 3, step 7)
Every run is from a clean tree at the commit named with it. Three training seeds are given as their mean and, in round brackets, their spread (largest minus smallest value) or their range where it says so. Model rates are on the 900 report scenes of the validation split of `development_v2`, which the selection of a model never saw. All numbers are development numbers and measure no criterion.

### Survey of the place of the box
Eight surveys of 1,000 scenes each (seeds 0–999, 5 planner seeds, the evaluation margin of 0.01 m), one per bin of the place on the direct motion: `runs/2026-12-04_1310_survey_place_0p1_0p2` to `runs/2026-12-04_1319_analysis_place_0p8_0p9` (`13f3412`). "Pairs given up" is the share of the start and goal pairs that got a box but kept none, of those pairs and the kept scenes; the configured mean width is 0.350 m.

| Place | Queries solved | Scenes unsolved | Pairs given up | Boxes redrawn per scene | Kept width, mean | Over / under | Scenes with 2+ classes |
|---|---|---|---|---|---|---|---|
| 0.1–0.2 | 5,000 | 0 | 62.2 % | 8.6 | 0.330 m | 19.8 / 4.1 % | 67.2 % |
| 0.2–0.3 | 5,000 | 0 | 37.9 % | 3.3 | 0.339 m | 20.8 / 5.2 % | 66.2 % |
| 0.3–0.4 | 4,995 | 1 | 25.5 % | 1.9 | 0.342 m | 24.6 / 5.6 % | 70.9 % |
| 0.4–0.5 | 5,000 | 0 | 20.4 % | 1.4 | 0.344 m | 25.5 / 6.0 % | 70.4 % |
| 0.5–0.6 | 4,995 | 1 | 21.0 % | 1.5 | 0.351 m | 26.5 / 5.8 % | 71.6 % |
| 0.6–0.7 | 4,995 | 1 | 25.2 % | 1.8 | 0.345 m | 24.9 / 5.6 % | 73.1 % |
| 0.7–0.8 | 4,995 | 1 | 36.8 % | 3.1 | 0.340 m | 23.3 / 5.7 % | 71.4 % |
| 0.8–0.9 | 5,000 | 0 | 61.1 % | 8.3 | 0.331 m | 20.8 / 5.4 % | 69.1 % |

The unsolved scene is seed 169 in each of the four bins; no goal is proven unreachable, and start and goal keep 20.0 mm from the box in every bin. The owner set the place to 0.2–0.8 (`docs/DECISIONS.md`, 2026-12-04, "The box is placed from 0.2 to 0.8 of the direct motion").

### Surveys of the two OOD sets
From `ad97aa6`, seeds 0–999, 5 planner seeds, 0.01 m.

- **"OOD size and yaw"** (`runs/2026-12-04_1355_survey_ood_size_yaw`, `runs/2026-12-04_1357_analysis_ood_size_yaw`, `runs/2026-12-04_1357_long_search_ood_size_yaw_unsolved`): 993 of 1,000 scenes solved. 7 scenes stay unsolved after a long search with 200,000 samples and 5 seeds: 3, 533, 782, 790, 869, 881, 934. For all 7 the links that the first joints move are connected, so nothing is proven unsolvable. The cap is 99.3 %. Classes left / right / over / under: 23.8 / 25.6 / 41.3 / 9.3 %. 594 of the 993 solved scenes have two or more classes. 11 goals were rejected as proven unreachable, and the slowest scene took 9.4 s to generate.
- **"OOD place"** (`runs/2026-12-04_1411_survey_ood_place`, `runs/2026-12-04_1412_analysis_ood_place`): 5,000 of 5,000 queries solved, every scene by every seed, so the cap is 100 %. Classes left / right / over / under: 37.3 / 37.2 / 20.5 / 5.0 %. Scenes with 1 / 2 / 3 / 4 classes: 308 / 571 / 117 / 4.
- **The kept boxes of "OOD place" are smaller than its configured range:** mean thickness 0.056 m against 0.060 m, mean width 0.331 m against 0.350 m, as at the ends of the place survey. So "OOD place" differs from training in the size of the box too, and its success rate is likely somewhat optimistic. The config is not changed (owner, 2026-12-04).

### The datasets of step 7
Expert of before: 50 shortcut iterations, margin 0.02 m. Every target passes the generator's check at K = 16.

| | `data/2026-12-04_1436_development_v2` | `data/2026-12-05_0831_ood_size_yaw_development` | `data/2026-12-05_0837_ood_place_development` |
|---|---|---|---|
| Commit, generation | `e2b984f`, 5.44 h with 12 workers | `3762d5a`, 351 s | `3762d5a`, 235 s |
| Scenes (seeds) | train 40,000–59,999, validation 60,000–60,999 (100 to select, 900 to report), development test 61,000–61,999 | development 0–999 | development 0–999 |
| Planner seeds | 20 | 5 | 5 |
| Paths | 439,800 of 440,000 | 4,935 of 5,000 | 5,000 of 5,000 |
| Scenes without a path | 10 (training) | 13 | 0 |
| Left / right / over / under | 35.1 / 33.7 / 26.1 / 5.1 % | 20.5 / 23.5 / 47.4 / 8.6 % | 36.8 / 36.5 / 22.4 / 4.4 % |
| Scenes with 1 / 2 / 3 / 4 classes | 3,538 / 12,042 / 5,924 / 486 | 479 / 487 / 20 / 1 | 348 / 527 / 124 / 1 |
| Content hash | `3253ac24…` | `7f99dccb…` | `3f49e414…` |

In `development_v2` the 200 queries without a path hit the iteration limit, all in 10 training scenes that no planner seed solved; the validation and development test splits are complete. Shortcut and prune changed the class of 9.5 % of its paths.

The OOD development sets hold the scenes of the OOD surveys and are there so that a model can be judged on them (`scripts/evaluate_model.py`, `docs/DECISIONS.md`, 2026-12-05). The expert plans at 0.02 m with 5 seeds. It leaves 13 scenes of "OOD size and yaw" without a path: the 7 that the survey left unsolved, and 6 that RRT-Connect solves at 0.01 m.

### Paths per scene
Twelve runs from `37e4a42`, summarized in `runs/2026-12-05_0815_summary_paths_per_scene` (`881a2d1`). The settings have equal optimizer steps: k = 5 with 300 epochs, k = 10 with 150, k = 20 with 75. The table gives the mean and, in brackets, the range of the seeds.

| Setting | Any of 8 | Per sample | Class coverage | Samples with a link through the box | Drop of any of 8 with the box of another scene |
|---|---|---|---|---|---|
| k = 5 | 76.9 % (73.2–79.6) | 36.6 % (32.1–40.4) | 51.2 % | 21.8 % (21.0–22.4) | 39.6 points (37.9–40.9) |
| k = 10 | 79.5 % (77.2–80.8) | 39.8 % (36.4–42.5) | 52.9 % | 16.4 % (15.5–17.0) | 43.5 points (42.9–43.8) |
| k = 20 | 80.9 % (78.6–84.4) | 43.0 % (40.2–47.1) | 54.7 % | 14.4 % (13.9–14.8) | 46.6 points (44.7–50.1) |
| 5,000 scenes, k = 20 | 66.6 % (66.2–67.0) | 31.4 % (30.7–32.7) | 43.0 % | 28.6 % (25.6–33.0) | 28.9 points (24.7–32.0) |

The owner chose k = 20 with 75 epochs for item 4, and no dataset with 50 planner seeds is made (`docs/DECISIONS.md`, 2026-12-05). Scenes against paths, at about 100,000 training paths each: 20,000 scenes with k = 5 beat 5,000 scenes with k = 20 by about 10 points.

Of the paths that fail at the box without a link through it, 23 to 35 % do not touch the box and fail only on the 0.01 m margin. The decoder at the mean of the posterior is collision-free for 38.4 to 55.8 % of the expert paths of a scene. Both ranges are over the twelve models (`docs/BACKLOG.md`, a loss that accounts for the clearance).

### Item 4: the encodings and the no-box control, k = 20
The configs are in `configs/tuning/encodings_k20/`. The six runs, `runs/2026-12-05_0841_encodings_k20_tool_frame_s0` to `runs/2026-12-05_1147_analysis_encodings_k20_no_box_s2`, are from `3762d5a`; the base runs are the k = 20 runs of the measurement. They reused the stored target checks of k = 20. The 18 OOD evaluations, `runs/2026-12-05_1157_evaluation_cvae_ood_size_yaw_k20_base_s0` to `runs/2026-12-05_1306_evaluation_cvae_ood_place_k20_no_box_s2`, are also from `3762d5a`; each takes about 4 minutes. Everything is summarized in `runs/2026-12-05_1956_summary_item_4` (`c01dbc1`). Mean of three seeds, with the spread in brackets:

| 900 report scenes | Any of 8 | Per sample | Coverage left / right / over / under | Any of 8 with the box of another scene (drop) | Samples with a link through the box |
|---|---|---|---|---|---|
| base | 80.9 % (5.9) | 43.0 % (6.9) | 56.0 / 50.5 / 55.0 / 11.2 % | 34.3 % (−46.6 points) | 14.4 % |
| `tool_frame` | 79.6 % (4.2) | 42.5 % (5.3) | 55.3 / 46.2 / 53.1 / 10.4 % | 33.5 % (−46.1 points) | 15.5 % |
| no box | 51.9 % (8.3) | 18.8 % (6.2) | 33.8 / 29.4 / 31.4 / 2.7 % | 51.9 % (0, the model is never shown a box) | 55.3 % |

On the two OOD development sets, any of 8 is over all 1,000 scenes and per sample over the judged scenes. The judged scenes are those with an expert path: 987 for "OOD size and yaw", 1,000 for "OOD place".

| | OOD size and yaw: any of 8 | per sample | OOD place: any of 8 | per sample |
|---|---|---|---|---|
| base | 42.9 % (13.1; 48.2 / 45.4 / 35.1) | 19.9 % (10.4) | 60.6 % (1.0) | 26.3 % (1.9) |
| `tool_frame` | 45.3 % (8.4) | 21.4 % (6.3) | 61.2 % (3.8) | 29.5 % (3.1) |
| no box | 5.7 % (2.5) | 1.4 % (0.7) | 12.5 % (6.5) | 2.6 % (1.2) |

- **Caps, against the RRT-Connect runs below:**
  - "OOD size and yaw": the expert left 13 of the 1,000 scenes without a path, and these count as model failures. RRT-Connect (planner seed 0, 0.01 m) solves 6 of them: seeds 78, 350, 457, 486, 666 and 831. The other 7 are the 7 unsolved scenes of the survey. The cap of a model is 98.7 %, that of RRT-Connect 99.3 %.
  - "OOD place": no scene is without an expert path, so both caps are 100 %.
- **Failure reasons:** 99.8 to 100 % of the failed samples fail at the box, in every setting and on every set. Per model, floor failures are 20 to 90 of 7,200 to 8,000 samples and robot failures 0 to 5; no sample fails on the joint limits or on a value that is not finite.
- **Samples with a link through the box:**
  - "OOD size and yaw": 42.2 % (base), 40.5 % (`tool_frame`) and 94.0 % (no box);
  - "OOD place": 25.0 %, 25.2 % and 81.5 %.
- **Box failures without a link through the box that fail only on the margin:** on the report scenes 34.5 % (base), 32.4 % (`tool_frame`) and 17.6 % (no box).
- **The no-box models were selected at epochs 6 to 9,** inside the KL warm-up, at a KL weight of 0.05 to 0.07, and carry 7.4 to 8.2 nats; the other six models carry 6.0 to 6.4.

### The model after the last epoch
The selected base models of k = 20 were analyzed again with the model after epoch 75, on the same 900 report scenes: `runs/2026-12-05_1957_analysis_last_paths_k20_s0_base_s0`, `runs/2026-12-05_2012_analysis_last_paths_k20_s1_base_s1` and `runs/2026-12-05_2028_analysis_last_paths_k20_s2_base_s2` (`c01dbc1`). The selected models are those of `runs/2026-12-05_0314_analysis_paths_k20_s0_base_s0` and the two after it.

| Seed | Selected epoch | Any of 8: selected / last | Per sample: selected / last | Any of 8 on 700 training scenes: selected / last |
|---|---|---|---|---|
| 0 | 51 | 84.4 / 74.9 % | 47.1 / 34.9 % | 88.1 / 80.7 % |
| 1 | 48 | 78.6 / 77.4 % | 41.7 / 38.9 % | 85.7 / 81.7 % |
| 2 | 48 | 79.7 / 72.3 % | 40.2 / 32.8 % | 86.6 / 77.3 % |
| Mean | | 80.9 / 74.9 % | 43.0 / 35.5 % | 86.8 / 79.9 % |

- **The last model is below the selected one in every seed:**
  - any of 8: by 1.1 to 9.6 points, 6.0 in the mean;
  - per sample: by 2.8 to 12.2 points, 7.5 in the mean;
  - also on the training scenes.
- **Its any-of-8 rate on the 100 selection scenes** is 63 / 72 / 68 %, against the 74 / 76 / 77 % at which the selected models were chosen.
- **The last model is also worse on the training scenes,** so the model fluctuates between epochs (`docs/BACKLOG.md`).
- **The final training selects by any of 8 on 300 selection scenes,** and not before the end of the KL warm-up. The last epoch is no selection rule; `--checkpoint last` stays as a diagnostic (`docs/DECISIONS.md`, 2026-12-05).

### RRT-Connect on the development test and the OOD sets
`scripts/evaluate.py` with `configs/evaluation/development_v2.yaml`, `ood_size_yaw.yaml` and `ood_place.yaml`, from `3762d5a`:
- `runs/2026-12-05_1852_evaluation_development_v2_rrt_connect` (seeds 61,000–61,999, the development test of `development_v2`);
- `runs/2026-12-05_1901_evaluation_ood_size_yaw_rrt_connect` and `runs/2026-12-05_1913_evaluation_ood_place_rrt_connect` (seeds 0–999).

Each run makes one query per scene with planner seed 0, a 5 s limit and the margin of 0.01 m. By the owner's account the machine was quiet: the development machine (Apple M2 Pro, 12 cores). `scripts/evaluate.py` does not record the load, so these are development times with the load not recorded, not times for C2 (`docs/DECISIONS.md`, 2026-12-05).

Times are in seconds as median / mean / 95th percentile. They are over the 995 timed queries (the first 5 are warm-up); the times of the steps are over the solved ones.

| | Success | Planning time | Search | Shortcut and prune | Post-processing |
|---|---|---|---|---|---|
| Development test | 1,000 of 1,000 | 0.297 / 0.334 / 0.631 | 0.069 / 0.082 / 0.181 | 0.218 / 0.252 / 0.522 | 0.033 / 0.037 / 0.061 |
| OOD size and yaw | 993 of 1,000 (7 timeouts) | 0.415 / 0.468 / 0.798; solved: 0.414 / 0.441 / 0.787 | 0.133 / 0.145 / 0.273 | 0.269 / 0.296 / 0.579 | 0.039 / 0.043 / 0.073 |
| OOD place | 1,000 of 1,000 | 0.342 / 0.371 / 0.708 | 0.067 / 0.083 / 0.189 | 0.264 / 0.288 / 0.569 | 0.038 / 0.045 / 0.089 |

- **The 7 timeouts** of "OOD size and yaw" are the 7 unsolved scenes of its survey.
- **No query raised an error,** and no valid path came after the limit.
- **4 of the 3,000 timed trajectories come closer to the box than 0.01 m,** although their paths keep the margin. They count as successes, since success is judged on the path. They are listed in "Known issues".

### Findings of step 7
- **The box now matters:** a model trained without it is 29 points below the base model in any of 8 on the report scenes, against 1 to 3 points with the box at the middle of the motion (step 6). It is 37 points below on "OOD size and yaw" and 48 points below on "OOD place".
- **`tool_frame` is not separated from base:** on no set does any of 8 differ by more than the spread of the seeds.
  - Any of 8: −1.3 points on the report scenes, +2.4 on "OOD size and yaw", +0.6 on "OOD place".
  - Only per sample on "OOD place" does it lie above base in every seed: 28.3–31.4 % against 25.2–27.2 %.
  - The difference in the box swap of step 6 is gone: a drop of 46.1 against 46.6 points.

  It stays a switch, off by default (`docs/DECISIONS.md`, 2026-12-05).
- **The models generalize poorly to both OOD sets:**
  - From 80.9 % on the report scenes, any of 8 falls to 60.6 % on "OOD place" and to 42.9 % on "OOD size and yaw".
  - The failures move toward links through the box: 42 % of the samples on "OOD size and yaw", against 14 % on the report scenes.
  - The base models spread by 13 points on "OOD size and yaw", against 6 on the report scenes. A model selected on development scenes is not necessarily the best one out of distribution.
- **The model selected on 100 scenes is above the model after the last epoch** in every seed, by 1.1 to 9.6 points in any of 8, 6.0 in the mean, but the selection is noisy. Models were selected inside the warm-up: the no-box controls, and in the measurement one run of 5,000 scenes. Any of 8 moves by up to about 20 points between two passes.

## The end of phase 3
Item 8 of the plan, set by the owner on 2026-12-05 (`docs/DECISIONS.md`, "The rest of phase 3" and the entries after it). Every run is from a clean tree at the commit named with it. Three training seeds are given as their mean and, in round brackets, their spread (largest minus smallest value). All model numbers are development numbers and measure no criterion; nothing here comes from the final test split or from a model on the final OOD sets.

### The selection after the warm-up
A model of the CVAE is selected only from the end of the KL warm-up on (`validation.selection_start: after_warmup`, `52d250a`, reviewed). Stored runs, whose configs lack the key, load with `first_pass`, the selection of before; every older tuning config pins it. The config refuses `after_warmup` with a warm-up as long as the training, and the training stops with an error if not even the last pass may be selected. The shipped `cvae.yaml`, `cvae_wide.yaml` and `mse.yaml` select after the warm-up. The same commit removed the comparison of wall-clock times from a unit test of the metrics, which had failed once under load.

### The learning curve over scenes
On `development_v2` (k = 20, base encoding, the defaults of step 6), from `013b64a`: `runs/2026-12-05_2225_curve_cvae_scenes20000_s0` to `runs/2026-12-06_0541_analysis_curve_cvae_scenes5000_s0_base_s0`, summarized in `runs/2026-12-06_2104_summary_end_of_phase_3` (settings `curve_*`). Every run has about 234,000 optimizer steps (75, 150 and 300 epochs), the warm-up and the validation interval scaled with them. The model is selected by any of 8 on the 300 validation scenes with the lowest seeds, after the warm-up, and reported on the other 700.

| Training scenes | Seeds | Selected epochs | Any of 8 | Any of 64 | Per sample | Class coverage |
|---|---|---|---|---|---|---|
| 5,000 | 1 | 192 of 300 | 67.6 % | 86.1 % | 32.3 % | 44.3 % |
| 10,000 | 3 | 138 / 102 / 84 of 150 | 77.0 % (2.4) | 90.9 % (1.6) | 40.1 % (2.0) | 51.1 % (1.8) |
| 20,000 | 3 | 51 / 48 / 48 of 75 | 80.5 % (6.0) | 93.7 % (1.7) | 43.3 % (6.9) | 54.9 % (6.7) |
| 20,000, MSE baseline | 1 | 75 of 75 | 19.0 % | – | 19.0 % | 11.8 % |

- Any of 8 rises by 3.4 points from 10,000 to 20,000 scenes: more than the spread at 10,000 scenes, not more than that at 20,000. With the rule read with the larger spread, the final training set has 20,000 scenes (owner, `docs/DECISIONS.md`, 2026-12-06).
- The models of 20,000 scenes are those of step 7, weight for weight: the selection on 300 scenes chose the same epochs.
- The MSE baseline was selected at its last pass, so the final training gives it 300 epochs.

### The final sets
Generated by the owner in part A from `e6da958`, with the expert of `development_v2` (50 shortcut iterations, margin 0.02 m). Every target passes the generator's check at K = 16.

**The final dataset,** `data/2026-12-06_0818_final` (content hash `6d7afc9c…`, 5.46 h with 12 workers, 20 planner seeds):

| Split | Scene seeds | Queries solved | Paths | Scenes without a path |
|---|---|---|---|---|
| train | 100,000–119,999 | 399,780 of 400,000 | 399,780 | 11 |
| validation | 120,000–120,999 | 19,980 of 20,000 | 19,980 | 1 (seed 120406) |
| test | 121,000–121,999 | 20,000 of 20,000 | 20,000 | 0 |

Every query without a path hit the iteration limit, all in scenes that no planner seed solved. The training split has the classes left / right / over / under in 34.7 / 34.1 / 26.1 / 5.1 % of its paths; shortcut and prune changed the class of 9.6 %. Of the test split only these counts are reported before phase 5.

**The final OOD sets,** surveyed with 5 planner seeds at 0.01 m from `e6da958`:
- **"OOD size and yaw"**, seeds 130,000–130,999 (`runs/2026-12-06_1347_survey_ood_size_yaw_final`, `runs/2026-12-06_1349_analysis_ood_size_yaw_final`): 991 scenes solved by every seed, 9 by none. The long search of the 9 with 200,000 samples and 5 seeds solved none of its 45 queries (`runs/2026-12-06_1350_long_search_ood_size_yaw_final_unsolved`). For all 9 the links that the first joints move are connected, so none is proven unsolvable: 130013, 130048, 130149, 130384, 130536, 130558, 130585, 130865, 130904. The cap of the survey is 99.1 %. 16 goals were rejected as proven unreachable before a scene was kept; the slowest scene took 8.5 s to generate.
- **"OOD place"**, seeds 140,000–140,999 (`runs/2026-12-06_1358_survey_ood_place_final`, `runs/2026-12-06_1359_analysis_ood_place_final`): every scene solved by every seed, so the cap is 100 %. No goal was proven unreachable.

**The final OOD datasets with expert paths** (5 planner seeds, 0.02 m, split `test`):

| | `data/2026-12-06_1400_ood_size_yaw_final` | `data/2026-12-06_1407_ood_place_final` |
|---|---|---|
| Generation | 426 s | 246 s |
| Paths | 4,915 of 5,000 | 5,000 of 5,000 |
| Scenes without a path | 17 | 0 |
| Cap of a model judged through it | 98.3 % | 100 % |
| Content hash | `ff7880d0…` | `70120c6f…` |

The 17 scenes of "OOD size and yaw" without an expert path are the 9 unsolved scenes of the survey and 8 that the survey solved at 0.01 m: 130078, 130332, 130336, 130571, 130757, 130763, 130810, 130992. The cap of RRT-Connect comes from its own run with planner seed 0 in phase 5. The final OOD sets stay untouched until phase 5, as the test split (`docs/DECISIONS.md`, 2026-12-06).

### The final training
Run by the owner in part B from `e6da958` on `data/2026-12-06_0818_final` (`configs/tuning/final/`): `runs/2026-12-06_1439_final_cvae_s0` to `runs/2026-12-06_2017_analysis_final_mse_s2_base_s2`, summarized in `runs/2026-12-06_2104_summary_end_of_phase_3` (settings `final_cvae` and `final_mse`). The CVAE trains for 75 epochs with a warm-up of 13 and a pass every 3, the MSE baseline for 300 epochs with a pass every 12. Both are selected by any of 8 on the validation scenes 120,000–120,299, the CVAE after the warm-up.

They are reported on the other 699 scenes of the validation split. Scene 120406 has no expert path, so it is not in the split and not in the count (`docs/DECISIONS.md`, 2026-12-06).

| Model | Selected epoch | Any of 8 | Any of 64 | Per sample | Class coverage |
|---|---|---|---|---|---|
| CVAE s0 | 48 of 75 | 83.8 % | 94.6 % | 48.0 % | 59.9 % |
| CVAE s1 | 36 of 75 | 79.8 % | 93.0 % | 44.1 % | 54.7 % |
| CVAE s2 | 63 of 75 | 81.1 % | 93.7 % | 43.9 % | 53.8 % |
| **CVAE** | | **81.6 % (4.0)** | **93.8 % (1.6)** | **45.3 % (4.1)** | **56.2 % (6.1)** |
| MSE s0 | 108 of 300 | 16.7 % | – | 16.7 % | 10.7 % |
| MSE s1 | 144 of 300 | 16.5 % | – | 16.5 % | 10.3 % |
| MSE s2 | 12 of 300 | 15.6 % | – | 15.6 % | 9.8 % |
| **MSE** | | **16.3 % (1.1)** | – | **16.3 % (1.1)** | **10.3 % (0.8)** |

- **The MSE baseline returns one path per scene,** so its any of 8 is its per-sample rate.
- **No MSE seed was selected at its last pass,** so none was trained again at 600 epochs: the owner ran the check of the 600-epoch rule, and it found every seed selected before its last pass. Seed 2 was selected at its first pass.
- **Coverage by class,** the share of the report scenes where the expert has the class and a successful sample of the model has it too, mean of three seeds: CVAE left / right / over / under 56.6 / 53.9 / 56.0 / 13.9 %, MSE 6.7 / 6.6 / 12.0 / 1.0 %.
- **Failures:**
  - CVAE: 2,908 to 3,135 of the 5,592 samples per seed fail. 2,903 to 3,127 of them fail at the box, 35 to 58 on the floor (most also at the box), one sample of seed 2 on the robot itself. 26 to 29 % of the box failures have a link through the box; of all samples 14.6 to 15.3 %.
  - MSE: 582 to 590 of the 699 paths fail, all at the box; 53 to 57 % of those have a link through it.
- **C4, development result:** per sample 45.3 % against 16.3 %, class coverage 56.2 % against 10.3 %. The CVAE is above the baseline in both in every seed; the lowest lower bound of the 95 % interval of the CVAE per sample, 40.3 %, is above the highest upper bound of the MSE, 19.7 %. C4 is measured on the final test set in phase 5.

### Findings of the end of phase 3
- **The final CVAE repeats the curve at 20,000 scenes** on new scenes: any of 8 81.6 % (4.0) against 80.5 % (6.0), per sample 45.3 % (4.1) against 43.3 % (6.9). The models differ from those of the curve, since their training scenes differ.
- **Training the MSE baseline four times longer did not raise its rate:** 16.3 % per sample at 300 epochs against 19.0 % at 75 epochs on the scenes of `development_v2` (other scenes, one seed). Its three seeds were selected at epochs 12, 108 and 144.
- **"Under" stays rare and poorly covered:** 5.1 % of the training paths, and the CVAE covers it in 13.9 % of the report scenes where the expert found it.

## Renders
- The confirmed look (`docs/DECISIONS.md`, 2026-12-01), commit `d442615`, clean tree: `runs/2026-12-01_1432_example_renders_confirmed_train/figures/` (training scenes 8 and 7) and `runs/2026-12-01_1432_example_renders_confirmed_ood/figures/` (OOD scenes 388 and 569). These still show the path after shortcut and prune; since `6f1ecf1` the line is the spline and the motion the timed trajectory, as in the images of the survey scenes (section "Scene surveys") and in the animation.
- The animation of the README, `docs/assets/motion.gif`: training scene 8 with planner seed 0 (the arm passes the box on the left), 800 × 450 px, 20 frames per second in real time, 58 frames of 50 ms with the last one held 1.0 s longer, 3.9 s per loop (0.5 s at rest, the trajectory of 1.83 s, 0.5 s at rest, then the hold), 0.79 MB, looping. The file stores 38 frames, since identical frames at rest are merged. Made by `scripts/make_readme_assets.py` from the frames of `runs/2026-12-01_1727_readme_motion_frames` (commit `6f1ecf1`, clean tree). All frames share one palette of 256 colours built from the colours of the scene and refined, every pixel has the palette entry nearest to its colour, and a fixed pattern of 3 levels hides the steps of the floor gradient (`docs/DECISIONS.md`, 2026-12-01, the last three entries). `docs/assets/assets.json` records how far the colours are from the frames of the run: for single pixels the largest difference of a channel is 1.5 of 255 levels in the mean, 6 at the 99th percentile and 27 at most; the mean colour of a patch of 9 × 9 pixels is shifted by 6.4 levels at most. Throwaway check on five frames across the motion: no patch inside a blue joint cap is shifted by more than 6 levels, no neutral pixel is drawn pink, neutral pixels are 1.5 to 4.9 levels bluer than red, and no pixel changes between two frames where the frames of the run are the same. Four earlier versions were each found faulty by a review: shifted colours (a palette per frame through matplotlib), flicker behind the moving arm (the error of the palette carried from pixel to pixel), blue-tinted grey links and a visible texture (the colour lookup of Pillow with a pattern of 8 levels), teal patches on the blue caps and a pink band on a grey link (a palette without refinement).
- The direct-path figure of the README, `docs/assets/direct_path.png`: the image of training scene 8 from `runs/2026-12-01_1728_direct_path_train`, copied byte for byte by `scripts/make_readme_assets.py`, with what that run measured recorded in `docs/assets/assets.json`.
- The direct-path diagnostic of the scene generator (`scripts/replay.py --direct-path`), commit `6f1ecf1`, clean tree: `runs/2026-12-01_1728_direct_path_train/figures/` (scenes 7 and 8) and `runs/2026-12-01_1728_direct_path_ood/figures/` (scene 388). In all three the tool position at q(s) lies inside the box, within the configured offset, and the robot at q(s) collides with the box: s = 0.500, 0.500 and 0.308; tool position in the box as fractions of the half extents [−0.496, +0.330, −0.346], [+0.219, +0.367, −0.448] and [−0.047, +0.013, −0.216]; distance of the robot at q(s) to the box −0.040 m in each, which is minus the radius of the link that passes through the box, a lower bound of the depth. A throwaway check of the review of the diagnostic found the same on 60 training and 60 OOD scenes of the generator before option A, with the measured offsets equal to those that the generator drew.
- Earlier looks: round two in `runs/2026-12-01_0745_example_renders_round2_*`, round one in `runs/2026-11-30_2222_example_renders_dark_*`, the first, light look in `runs/2026-11-30_2055_example_renders_*`, the Filament trial in `runs/2026-11-30_2245_filament_trial/` (`docs/BACKLOG.md`).

## CI of the merge of phase 2
Times are UTC on 2 December 2026; a run is named by its number in the workflow "CI", with its id in brackets.

| Run | Event | Commit tested | Result |
|---|---|---|---|
| #10 (46925952753) | push to `phase-2-expert-dataset` | `34b5973` | passed at 16:31: Ruff and 992 unit tests on ubuntu-latest and on macos-15; no integration job, as for every push to a branch |
| #11 (46927026401), first attempt | push to `main` (the merge) | `4f06258` | cancelled by run #12 while its jobs were installing, before any test had started; the jobs and the run were marked cancelled at 16:36:46–16:36:51 |
| #12 (46927131345) | pull_request, of pull request #2 | `4f06258`, the merge commit | passed at 16:44: Ruff clean, 992 unit tests on ubuntu-latest and on macos-15, integration tests 69 passed and 16 skipped (the rendering tests) |
| #11, re-run by the owner (attempt 2) | push to `main` | `4f06258` | passed, jobs 17:04–17:12: Ruff clean, 992 unit tests on ubuntu-latest and on macos-15, integration tests 69 passed and 16 skipped |

- Pull request #2 was merged at 16:35:41 as `4f06258`. At that time run #10 had passed; the run of the pull request for `34b5973`, the only one with the integration job, did not exist yet. It was created at 16:36:41, a minute after the merge and seven minutes after the push of `34b5973`, the commit that it names, and is run #12.
- Run #12 did not test the branch: all three of its jobs checked out `4f06258` as `main`. A pull_request event of a pull request that is already merged carries the ref of the base branch. So run #12 was in the concurrency group of the push run on `main`, `ci-CI-refs/heads/main`, and cancelled it ("Canceling since a higher priority waiting request for ci-CI-refs/heads/main exists"). The workflow is changed for this, see "Runs on main are not cancelled in progress" in `docs/DECISIONS.md` (2026-12-02).
- The merge commit is therefore tested twice with the same result, by run #12 and by the re-run of run #11. The re-run is the first push run on `main` that finished since `d59985c`; it saved the robot model cache, which later pull requests can restore, and the pip caches of both systems, which the changed workflow no longer reads (their keys are those of `setup-python`). For this attempt the API gives a start at 16:49:48 and its creation, with that of its jobs, at 17:04:36; what happened in the 15 minutes between is not known.
- The macOS job runs on `macos-15` since `34b5973`. In runs #10, #11 and #12 it was given a runner within 15 seconds (image `macos-15-arm64`, version 20261130.0572.1 in run #10 and 20261123.0558.1 in runs #11 and #12). On `macos-latest`, which is macOS 26, the job was not assigned a runner in nine attempts over two days, 1 and 2 December ("The macOS job of CI runs on macos-15" in `docs/DECISIONS.md`).
- Every macOS job on `macos-15` that ran to its end (runs #10 and #12 and the re-run of #11) restored the pip cache that run #1 had written on macOS 26 on 29 November, and installed a `toppra` wheel from it (`toppra-0.6.3-cp311-cp311-macosx_10_9_universal2.whl`, the name of the wheel that run #1 built; that it is the same file rests on the restored cache key, not on a hash); `toppra` has not been built on macOS 15 yet. The cache key is changed for this, see "The pip cache of CI is keyed by the OS version" in `docs/DECISIONS.md` (2026-12-02).
- MuJoCo 4.0.1 was installed in every job of these runs that got as far as installing MoveFree, which is every job but those of the cancelled first attempt of run #11.
- The earlier runs of the branch, #6 to #9 on 1 December: on ubuntu-latest two unit tests and one integration test failed in runs #6 and #7 (commit `6384199`), for two causes. The runners installed MuJoCo 4.1.0, which no longer shows the distance issue that two tests pin (fixed by the pin `mujoco==4.0.1`, `0051f3e`), and a camera fit of a degenerate scene came out on the other side of zero by rounding (fixed in `7f49546`). With both fixes every Linux job of runs #8 and #9 passed; their macOS jobs never got a runner.

## Pull requests of phase 3
Read from GitHub on 3 December 2026; times are UTC.

- **Pull request #3, merged.** The owner merged it on 2 December at 20:36:31 with the branch at `3f2f02d`, as the merge commit `8280a8f` on `main`. It is a merge commit with two parents, `4f06258` and `3f2f02d`, not a squash, so the five commits of the branch up to there are on `main` as they are: `68cc991` (start of the phase, CI concurrency and pip cache key), `0657835` (the owner's decisions and the plan), `e8da7b9` (step 1), `46e6db5` (step 2) and `3f2f02d` (the WIP status commit with the first stored training run; its text was due for review with step 3, and the open point was closed in `0aa9859`). CI on `main` passed for the merge commit: run #17 (46965224220), a push run with its three jobs, the unit tests on ubuntu-latest and on `macos-15` and the integration tests. Nothing is reverted.
- **Pull request #4, open as a draft:** opened on 3 December at 07:04:21 from `phase-3-il-models` into `main` and a draft since 07:05:41. It is there so that every push of the branch also runs the integration tests, which a push run of a branch other than `main` does not; it is merged only at the end of the phase. Since 2026-12-07 a draft pull request runs no CI job (`docs/DECISIONS.md`, 2026-12-07, "CI runs by event"). The rest of the phase, from step 3 on, reaches `main` through it.
- The owner pushes after every reviewed commit since 3 December, so that a new test runs on Linux at once (`docs/DECISIONS.md`, 2026-12-03).

## The choice of N and the repair budget (phase 4)
On the 700 report scenes 120,300–120,999 of the final validation split (`configs/evaluation/choice_validation.yaml`), by the rule of the owner in two stages. The numbers, the runs and the application of the rule are in `docs/DECISIONS.md`, 2026-12-07, "The choice of N and the repair budget". Development results, not criteria:

- RRT-Connect (planner seed 0) solved 700 of 700, at a median planning time of 318 ms (`runs/2026-12-07_1757_choice_rrt_connect`).
- Pure IL with N = 16 solved 90.0 %, 84.3 % and 89.4 % with the final CVAE of seeds 0, 1 and 2, at medians of 15.6 to 16.4 ms (`runs/2026-12-07_1811_choice_il_n16_s0`, `runs/2026-12-07_1945_choice_il_n16_s1`, `runs/2026-12-07_2031_choice_il_n16_s2`). With N = 8 it fell to 76.0 % and 78.1 % on seeds 1 and 2.
- IL-Hybrid with N = 16 and a repair budget of 0.05 s solved 700 of 700 with each seed, at medians of 17.4 to 18.5 ms. It ran the repair on 10.0 to 15.7 % of the queries and the fallback on 3.1 to 4.0 % (`runs/2026-12-07_1838_choice_il_hybrid_n16_b0p05_s0`, `runs/2026-12-07_2001_choice_il_hybrid_n16_b0p05_s1`, `runs/2026-12-07_2049_choice_il_hybrid_n16_b0p05_s2`).
- Every run was made on the development machine with its load stored. Stage 1 ran under a `--max-load` threshold whose value was not stored (at least 1.329), stage 2 under 1.19. These are the timings of the choice, not those of C2, which come from the final test set in phase 5.

## The OOD dry run (phase 4)
Six runs with the final CVAE of seed 0 on the OOD development sets, seeds 0–999, from a clean tree at `4f934eb`; information only, they do not change the choice (`docs/DECISIONS.md`, 2026-12-07, "The OOD dry run"). The chain read a load at rest of 0.61, a threshold of 1.11; one run was repeated once, none failed (`runs/2026-12-08_0615_ood_dry_run_chain/chain.log`). No run had an error or a query over the time limit, and every timed trajectory of the dry run was valid; 0 to 2 per run do not keep the margin at their samples in time (information only). The repeated run did not start at its first attempt (exit code 3, the load above the threshold) and wrote nothing. RRT-Connect of step 7 (planner seed 0, at `3762d5a`, its load not stored) is a loose reference.

| Set | Method | Solved | Median / p95 planning time | Repair / fallback share |
| --- | --- | --- | --- | --- |
| OOD size and yaw | RRT-Connect (step 7) | 993 / 1000 | 415 / 798 ms | – |
| | pure IL, N 16 | 483 / 1000 (48.3 %) | 12.2 / 34.5 ms | – |
| | IL-Hybrid, N 16, 0.05 s | 993 / 1000 | 41.3 / 712 ms | 51.7 % / 30.0 % |
| | IL-Hybrid, N 16, 0.1 s | 993 / 1000 | 41.2 / 539 ms | 51.7 % / 9.2 % |
| OOD place | RRT-Connect (step 7) | 1000 / 1000 | 342 / 708 ms | – (998 valid trajectories under the check of step 7, see "Known issues") |
| | pure IL, N 16 | 700 / 1000 (70.0 %) | 15.9 / 39.6 ms | – |
| | IL-Hybrid, N 16, 0.05 s | 1000 / 1000 | 21.9 / 290 ms | 30.0 % / 7.9 % |
| | IL-Hybrid, N 16, 0.1 s | 1000 / 1000 | 21.9 / 101 ms | 30.0 % / 1.6 % |

Runs: `runs/2026-12-08_0620_dry_run_ood_size_yaw_il_n16_s0`, `runs/2026-12-08_0625_dry_run_ood_size_yaw_il_hybrid_n16_b0p05_s0`, `runs/2026-12-08_0635_dry_run_ood_size_yaw_il_hybrid_n16_b0p1_s0`, `runs/2026-12-08_0646_dry_run_ood_place_il_n16_s0`, `runs/2026-12-08_0651_dry_run_ood_place_il_hybrid_n16_b0p05_s0`, `runs/2026-12-08_0657_dry_run_ood_place_il_hybrid_n16_b0p1_s0`.

- IL-Hybrid solves every scene that RRT-Connect solves: the 7 timeouts of "OOD size and yaw" are the 7 scenes that none of these runs solves (seeds 3, 533, 782, 790, 869, 881, 934), with either budget; RRT-Connect leaves them unsolved also with 200,000 samples (see "Known issues").
- The smaller budget sends three to five times as many queries to the full fallback (30.0 % against 9.2 %, 7.9 % against 1.6 %) and raises the p95 planning time (712 against 539 ms, 290 against 101 ms). It moves neither the success rate nor the median: on "OOD place" a free candidate sets the median, and on "OOD size and yaw", where only 48.5 % of the timed queries end at the check, a repair that ends within 0.05 s does.
- The median planning time of IL-Hybrid is 41 ms on "OOD size and yaw", where pure IL finds a free candidate in 48 % of the scenes, and 22 ms on "OOD place" (70 %).

## The final results (phase 5)
The final report `runs/2026-12-11_1224_final_report`, from a clean tree at `8b21b55` with `configs/report/final.yaml`, names the runs of every criterion and checks each against its role; its figures are `runs/2026-12-11_1224_results_figures`. Every run was made by the owner in five chains on the development machine (an Apple Silicon Mac, the models on the CPU), each from a clean tree at a named commit, with the load at rest read at its start and a run refused above it (see "Done in the last session"). The tables of every run are in `report.md` of the report.

| Set | Method | Solved (s0 / s1 / s2, or p0 / p1 / p2) | Median / p95 planning time |
| --- | --- | --- | --- |
| Final test | RRT-Connect (baseline) | 1,000 / 1,000 / 1,000 | 308 / 267 / 265 ms; p95 548–622 ms |
| | MoveFree-IL (CVAE), N 16 | 871 / 853 / 871 | 15.2–15.4 ms; p95 29–35 ms |
| | MoveFree-IL-Hybrid (CVAE), N 16, 0.05 s | 1,000 / 1,000 / 1,000 | 17.1 / 17.7 / 17.6 ms; p95 88–212 ms |
| | MoveFree-IL (MSE), one candidate | 153 / 152 / 176 | 0.5 ms; p95 18–20 ms |
| OOD size and yaw | RRT-Connect (baseline), p0 | 991 | 413 / 801 ms |
| | MoveFree-IL (CVAE) | 453 / 431 / 538 | 7.5–14.8 ms |
| | MoveFree-IL-Hybrid (CVAE) | 991 / 991 / 991 | 35.6–46.8 ms; p95 726–756 ms |
| OOD place | RRT-Connect (baseline), p0 | 1,000 | 344 / 692 ms |
| | MoveFree-IL (CVAE) | 706 / 645 / 720 | 15.0–17.1 ms |
| | MoveFree-IL-Hybrid (CVAE) | 1,000 / 1,000 / 1,000 | 22.8–23.7 ms; p95 327–415 ms |

- **The ablation of N** on the final test (`runs/2026-12-11_0059_final_test_il_n8_s0` to `runs/2026-12-11_0954_final_test_il_hybrid_n64_b0p05_s2`): MoveFree-IL solves 75.9–81.4 % with N = 8, 85.3–87.1 % with 16, 89.9–90.7 % with 32 and 91.6–91.8 % with 64, at medians of 14.3–14.5, 15.2–15.4, 15.7–16.5 and 17.1–18.3 ms. MoveFree-IL-Hybrid solves 1,000 of 1,000 with every N and model, at medians of 17.1 to 19.9 ms.
- **The size of the training set** (`runs/2026-12-11_1007_final_test_il_n16_scenes5000_s0` to `runs/2026-12-11_1102_final_test_il_hybrid_n16_b0p05_scenes10000_s2`; the models `runs/2026-12-11_0343_final_cvae_scenes5000_s0_base_s0` to `runs/2026-12-11_0723_final_cvae_scenes10000_s2_base_s2`): MoveFree-IL with N = 16 solves 74.5 / 77.4 / 74.8 % with the CVAE trained on 5,000 scenes, 83.7 / 80.8 / 85.0 % with 10,000, and 87.1 / 85.3 / 87.1 % with all 20,000. MoveFree-IL-Hybrid solves 1,000 of 1,000 with each, at medians of 19.6–21.0 ms (5,000), 17.8–18.7 ms (10,000) and 17.1–17.7 ms (20,000).
- **The coverage of the N = 16 candidates** on the test split of the final dataset: 66.6 % (63.6–69.5), 60.9 % (57.8–63.8) and 62.7 % (59.7–65.7) of the homotopy classes that the expert found (`runs/2026-12-11_1120_coverage_final_cvae_s0`, `runs/2026-12-11_1129_coverage_final_cvae_s1`, `runs/2026-12-11_1137_coverage_final_cvae_s2`).
- **The inference** of the CVAE for 16 candidates: a median of 0.193 to 0.194 ms per call on the CPU and 0.793 to 0.810 ms with MPS, whose paths differ from those of the CPU by at most 2.1e-6 rad (`runs/2026-12-11_0050_inference_final_test_il_n16_s0`, `runs/2026-12-11_0052_inference_final_test_il_n16_s1`, `runs/2026-12-11_0054_inference_final_test_il_n16_s2`). There is no CUDA machine; the GPU here is MPS.
- **C5 (b):** three pairs of runs on the first 50 scenes of the final test give the same verdicts and, in every query without a clock cut, the same paths; MoveFree-IL-Hybrid had a clock cut in 4 queries (scenes 121005, 121016, 121033, 121041), RRT-Connect and MoveFree-IL in none (`runs/2026-12-11_0039_final_reproduction_rrt_connect_p0` to `runs/2026-12-11_0047_final_reproduction_repeat_il_hybrid_n16_b0p05_s0`).
- The 9 scenes of "OOD size and yaw" that no method solves (130013, 130048, 130149, 130384, 130536, 130558, 130585, 130865, 130904) are the 9 of its survey that RRT-Connect left unsolved also with 200,000 samples (see "Known issues"), so 991 is the cap of that set.

## Done in the last session
The session of 2026-12-08 to 2026-12-11 did phase 5, parts 1 to 9, and ended the phase.

- **Part 1, the preparation** (2026-12-08, `c15d6cf` to `7af56bd`): the stored paths of every evaluation run, the clock cut of every query, the settings and models of the final sets, the coverage and the inference timing, the final report with its verdicts from named runs, the figures of the results. Every library increment was reviewed and committed on its own.
- **The runs, by the owner in five chains**, each from a clean tree at a named commit, with a pause of 75 s before each run and a run refused while the load is above the load at rest plus 0.5:
  1. `runs/2026-12-08_1215_final_test_chain` (`ca38941`): the final test and the repeat of the timed runs of C2; one run repeated, none failed.
  2. `runs/2026-12-10_2239_ood_reproduction_inference_chain` (`010ea0c`): the final OOD sets, the reproduction pairs of C5 (b) and the inference timing; two runs repeated, none failed.
  3. `runs/2026-12-11_0054_ablation_n_mse_chain` (`010ea0c`): the ablation of N and the MSE models as planners. From about 02:20 the load stayed above the threshold (a background job of macOS), and five runs were refused at every attempt and never started.
  4. `runs/2026-12-11_0312_c4_coverage_dataset_size_chain` (`010ea0c`): the six CVAE models of the dataset-size ablation were trained. Its nine C4 and coverage evaluations failed at once: the chain passed `--run` without the `runs/` prefix, and `scripts/evaluate_model.py` reads the path from the working directory, so no run folder was found. The command was at fault, not the library.
  5. `runs/2026-12-11_0943_completion_dataset_size_c4_chain` (`0896b58`): the five refused runs, the twelve dataset-size runs and the nine C4 and coverage evaluations, with a retry after 5 minutes up to 10 attempts; none repeated, none failed.
- **The configs of the report** named the runs after each chain (`010ea0c`, `cb60886`), and `0896b58` added the six dataset-size models to `configs/evaluation/final_test.yaml`.
- **The end of the phase** (`8b21b55` and the commit after it; `docs/DECISIONS.md`, 2026-12-11): the display names of the methods; the tables of C4, the coverage, the reproduction and the inference in `report.md` with a column per seed in the table of the verdicts; `scripts/replay.py --evaluation-run`, which draws the stored path and trajectory of an evaluation run; the README assets of the results, the training figure and the three methods side by side as a GIF and an MP4; the final report and its figures; the README with its results; the backlog entry of other planners marked as not planned.

## Open points
- **Nits of the last review left open** (the review of the end of phase 5, 2026-12-11); none changes a number or a verdict:
  - the cell of C2 in the table of the verdicts of `report.md` shows the final test and the repeat as two triplets without saying which is which (the final test first);
  - `report.md` names the method of a reproduction pair with "(CVAE)" from the roles, not from its training run, and the figures of the results name every learned run "(CVAE)"; both hold for the configs of today, which give these places only CVAE runs;
  - a frames run of `scripts/replay.py --evaluation-run` records 0 samples for the stored query and calls its path `shortened_path` also for a learned path, which was not shortened;
  - no unit test shows that `--evaluation-run` never plans; the code takes every scene from the run and refuses a scene that the run does not hold (tested).
  The fixes after the review changed `scripts/make_readme_assets.py` (ffmpeg replaces its own draft and reads no input; the label of a query that the judge rejected; a frame of another size is refused), `scripts/report_final.py` (a verdict without its numbers stops the report instead of showing a dash) and a log message of `scripts/replay.py`; the report, the figures and the frames runs were made at `8b21b55`, before them, and do not depend on them.
- **One scene of the final test set was planned in a review:** while checking that the MSE models load as planners (part 1 of phase 5), the reviewer agent generated the scene of seed 121,999 of the final test set and planned it with pure IL and the MSE model of seed 0, geometrically only; nothing was post-processed, stored or used for a choice. A development scene would have served as well. The final sets are otherwise unused before the runs of phase 5.
- The status sections "Validation of the MSE baseline" and "First stored run of the CVAE", committed as "WIP: pending review" in `b36df67` and `041ec55`, were reviewed with the cache of the target check on 2026-12-03: every number was compared with the stored runs, one was wrong (the range of the validation passes of the CVAE from epoch 200 on) and is corrected, and the sentences that read a result more firmly than its numbers allow are reworded.
- The check of the targets costs about 16 ms per path: on the development dataset 22 s with one path per class and 61 s with all paths, on the large development dataset about 10 minutes with one path per class and 27 minutes with all paths (throwaway timings and estimates). A check that passed is not made again for the same paths, configs, robot model and code (`data/target_checks/`, `docs/DECISIONS.md`, 2026-12-03), but every change of the library code makes the next run check once more. With "all paths" as the default this cost grows with the planner seeds of a dataset.
- CI of the branch, read from GitHub on 2 and 3 December 2026 (runs named by their id, from #18 on also by their number):
  - The push of `phase-3-il-models` at `0657835`, 19:00:17 UTC, started no run at first: GitHub showed a major outage of Actions ("Incident with Webhooks and Actions", open since 16:26 UTC). The run was created ten minutes late, at 19:10:44 (46948382587), and passed: Ruff and the unit tests on ubuntu-latest and on `macos-15`. It is the first run of the workflow of `68cc991`. Both jobs found no cache for the new `pip-` key and saved one (Linux 323 MiB, macOS 224 MiB); `toppra` was built from source on both systems, on `macos-15` for the first time, and the tests passed with it; Linux downloaded `torch-2.15.0+cpu` (209.5 MB).
  - The run of pull request #3 for the same commit (46948494702) is marked failed, but no test failed: the unit tests on ubuntu-latest and the integration tests passed, and the `macos-15` job was cancelled after 15 minutes without a runner ("The job was not acquired by Runner of type hosted even after multiple attempts", the capacity note for macOS arm64 runners). So `macos-15` got a runner within a minute in the push run and none in the run of the pull request, a minute later.
  - The push of `3f2f02d` (steps 1 and 2) at 19:59 UTC: the push run (46958211224) and the run of pull request #3 (46958221191) both passed, on ubuntu-latest and on `macos-15`, with the integration tests in the run of the pull request. The changes of step 1 to the workflow ran for the first time: the install of the CPU-only torch read `torch==2.15.0` from `pyproject.toml` and took the wheel from the cache, which was restored by the restore key since the hash of `pyproject.toml` had changed, and the step that checks the build found `+cpu`.
  - The push of `b36df67` (the five commits since `3f2f02d`) on 3 December, 06:34 UTC, run 47051118680 (#18): the unit tests failed on ubuntu-latest with 1 of 1,200 tests, `test_deviation_needs_an_expert_path_that_leaves_the_straight_motion` ("DID NOT RAISE AnalysisError"), and passed on `macos-15`; Ruff and the install passed on both systems, and on Linux the check of the CPU-only build. The test, added in `cdad05c` and never run on Linux before, gives `straight_line_deviation` a path whose inner waypoints are all at its start and expects a deviation of exactly zero. The function measured the goal of a path like any other waypoint: where on the segment it is nearest is the quotient of two dot products of the same three numbers, one from a matrix product and one from a vector product, and the nearest point is `start + fraction * (goal - start)`. On the development machine (macOS, arm64) both products are 27.863935671054485, the fraction is 1.0 and the deviation 0.0. The two ways to round that sum are 27.863935671054485 and 27.863935671054488; with the larger one as the divisor the fraction is 0.9999999999999999 and the deviation 6.7e-16 rad, which is not zero, so no error is raised. That the Linux runner rounded this way is concluded from the outcome of the test, not read from a log: there is no Linux machine here, the log shows no value, and that the scene of the test has the same numbers on the runner is assumed, since the fixture is generated when the tests run. The fix does not depend on this being the cause. The same defect shows on every platform with other numbers: for a path from -2.0 rad to -0.9 rad with its inner waypoints at the start the function returned 1.1e-16 rad, since `-2.0 + (-0.9 - -2.0)` is -0.8999999999999999. Fixed in the commit after `b36df67`: a finite waypoint that is one of the two ends of the segment has the distance zero by definition. No tolerance is changed. The deviation of each of the 5,000 targets of the development dataset is the same number, bit for bit, before and after (throwaway check on the development machine; the smallest is 0.119 rad). For a waypoint elsewhere on the segment, as in a straight path of K waypoints, rounding can leave a distance of up to about 1e-14 rad instead of zero (the reviews sampled random straight paths: up to 7.4e-15 rad for 6 joints, 16 waypoints and angles up to two turns, and exactly zero for a share that falls with the number of waypoints, from most paths of 3 waypoints to almost none of 16), so a comparison with zero did not reliably catch a straight expert path. In a second commit, on the owner's word, the check refuses an expert path whose deviation is below `STRAIGHT_MOTION_DEVIATION`, 1e-9 rad, which defines "on the straight motion" (`docs/DECISIONS.md`, 2026-12-03). The smallest deviation of an expert path in the development dataset is 0.119 rad (train 0.132, validation 0.220, test 0.119 rad; throwaway count over its 5,000 targets of 16 waypoints), eight orders of magnitude above the threshold and more than thirteen above the rounding, so no stored number changes; a straight motion collides with the box in every scene of the generator, so the expert has no such path.
  - Run #18 is the run of a push to a branch that is not `main`, which never runs the integration tests (`.github/workflows/ci.yml`); they were skipped for that reason, not because of the failure. No pull request was open at the time of the push. The owner opened pull request #4 for the branch at 07:04 UTC; its run on `b36df67`, #19 (47054959165), tests the commit without the fix and failed in the same test on ubuntu-latest (1 failed, 1,199 passed); its unit tests on `macos-15` and its integration tests passed. It is the first run of the integration tests on the commits since `3f2f02d`. The owner pushed the fix, `2fd431f`, at 07:20 UTC: run #20 (47057105234, push) and run #21 (47057114747, pull request) both passed, #21 with all three jobs, the unit tests on ubuntu-latest and on `macos-15` and the integration tests. The fix is confirmed on Linux.
  - Not tested on GitHub yet: what the concurrency group does when a pull_request event arrives after a merge.
- The owner has not seen the methods animation of phase 5 (`docs/assets/methods.gif` and `methods.mp4`, 2.7 MB and 0.5 MB), whose GIF uses the palette settings of the motion; the session checked frames of each clip by eye.
- The owner has not seen the last version of the README animation, and its last step, the refinement of the palette, was checked by measurements and tests but not by another review (`docs/DECISIONS.md`, 2026-12-01, the last entry on the palette). A light blue cast on the grey links is left.
- A throwaway measurement of a review, not stored as a run and not acted on: a trajectory of a noisy path with many waypoints can need more than the 2 % reserve of TOPP-RA and is then slowed down as a whole, which is no longer time-optimal (40 waypoints with 2 mrad of jitter: 6 of 60 on the UR5e limits). In the runs of the choice and of the OOD dry run of phase 4, 80 of 32,840 timed trajectories were slowed down, all of IL-Hybrid (0 to 20 per run); none of pure IL or RRT-Connect. It changes the duration of a trajectory, not the planning time.

## Next step
The pull request of `phase-5-evaluation` into `main`, opened as ready by the owner and merged with a merge commit after CI is green. After it the planned work of the project is done; any further work starts from `docs/BACKLOG.md` by a decision of the owner.

- Owner: push the branch, open the pull request, merge it when CI is green.

## Known issues
- **Unsolved OOD scenes:** of "OOD size and yaw", 7 of 1,000 scenes (seeds 3, 533, 782, 790, 869, 881, 934) are unsolved by RRT-Connect, also with 200,000 samples, without a proof that they cannot be solved. They stay in the set and count as failures of every method, which caps its success rate on seeds 0–999 at 99.3 %. "OOD place" has none.
  - The expert of the OOD development dataset leaves 6 more scenes of "OOD size and yaw" without a path; RRT-Connect solves them at 0.01 m. They cap a model judged through that dataset at 98.7 %.
  - The OOD set before step 7 had 8 unsolved scenes (99.2 %, `docs/DECISIONS.md`, 2026-12-01).
  - The final "OOD size and yaw" set (seeds 130,000–130,999) has 9 unsolved scenes, also with 200,000 samples, none proven unsolvable: a cap of 99.1 % in its survey. Its dataset with expert paths leaves 17 scenes without a path, a cap of 98.3 % for a model judged through it. The final "OOD place" set has none.
- **The safety margin holds at samples:** paths and trajectories keep the 0.01 m at samples at most 0.5° apart per joint, and can come closer between two samples; measured dips are at most about 0.1 mm (`docs/DECISIONS.md`, 2026-12-07). Since 2026-12-07 the evaluation judges a trajectory at samples of its spline and reports its samples in time for information. In the RRT-Connect runs of step 7, 4 of the 3,000 timed trajectories were judged invalid by the check in time (development test seeds 61225 and 61291, "OOD place" seeds 285 and 871); those runs keep their verdicts.
- **The judge samples a timed trajectory without a bound on the number of samples:** a trajectory whose spline lies far outside the joint limits would be sampled densely over its whole length, at its knots and in time. The shared post-processing never makes one: its spline passes through the waypoints of the path, which the planner has checked to be free before it post-processes the path, and through knots that its recheck found free. Only a planner that times a motion outside the shared post-processing could hand one in (found by the review of 2026-12-07).
- **The RRT-Connect times of step 7 have no load recorded;** they are development times. `scripts/evaluate.py` stores the load average at the start and the end of a run since 2026-12-07.
- **The selection on 100 validation scenes is noisy:** any of 8 moves by up to about 20 points between two passes, and models are sometimes chosen inside the KL warm-up (the no-box controls of step 7 at epochs 6 to 9). Of the base models on "OOD size and yaw", one is 10 to 13 points below the other two. The final training selects on 300 scenes and not before the end of the warm-up (`docs/DECISIONS.md`, 2026-12-05); its CVAE models were selected at epochs 36, 48 and 63 of 75, and its MSE models at epochs 12, 108 and 144 of 300. The any-of-8 rate of the MSE on the 300 selection scenes moves without a trend: over the 25 passes it spans 6.7–18.0 %, 8.3–19.7 % and 7.0–16.0 % for the three seeds, and changes by up to 8.0 points from one pass to the next.
- Shortcut and prune changes the homotopy class of about one path in ten, mostly toward "over". The dataset is labelled after shortcut and prune; the raw labels are stored next to them.
- "Under" is rare: 5.4 % of the paths of the development dataset, 272 paths, 5.9 % of the large development dataset and 5.1 % of `development_v2`. The models of step 7 cover it in about 11 % of the report scenes where the expert found it, against 46 to 56 % for the other classes (base and `tool_frame`); the final CVAE in 13.9 %, against 54 to 57 %.
- The training loss of a model and its judged success diverge: in step 6 a wider decoder and longer training lowered the training loss without raising success; the validation loss did not fall (`docs/BACKLOG.md`, a loss that accounts for the clearance to the box).
- **The models generalize poorly to the OOD sets:** with the box along the whole motion the true box now adds 29 points over no box at all (step 7; 1 to 3 points with the box at the middle, step 6). But any of 8 falls from 80.9 % on the report scenes to 60.6 % on "OOD place" and to 42.9 % on "OOD size and yaw", and more of the failed samples have a link through the box.
- The classic renderer has no soft shadows; shadows are lightened and the picture is averaged down from twice its size. In the viewer window an edge of the box shows through a ghost in front of it. The Filament renderer stays out (`docs/BACKLOG.md`).
- CI and rendering: the rendering tests need a graphics context and are skipped on the Linux runners (16 integration tests: 7 of `tests/integration/test_replay.py` and 9 of `tests/integration/test_scene_rendering.py`), so the pictures, the three-pass composite, the frames of a motion and the images of survey scenes are tested on macOS only, and only locally, since the macOS runner runs the unit tests alone. `toppra` 0.6.3 has no wheel for either runner and is built from source; the jobs of run #1 built it, on ubuntu-latest and on macOS 26; the later jobs took a wheel from the pip cache, on macos-15 the one of the macOS 26 cache, and it imported. Locally the integration tests take 4.5 minutes with the rendering tests and the unit tests 1 minute; on the runners the unit tests took 1.4 to 1.5 minutes (macos-15) and 1.3 to 2.7 minutes (Linux) and the integration tests 5.2 to 7.2 minutes, against limits of 20 and 30 minutes. The tests that compare a number that depends on the platform to a tight tolerance, the limit share of a slowed trajectory to 1e-4 and the colours of the GIF palette, passed on Linux and on macos-15.
- The viewer window of `scripts/replay.py` was run under `mjpython` and closed without an error, but what it showed was not inspected; the offscreen images were. A window of another shape than 16:9 shows more or less at its sides than the framing assumes.
- The first image that a renderer draws differs from later ones; it is dropped, and images are compared with a small tolerance.
- A goal that is proven unreachable costs about as much to prove as measuring the whole grid of the reachability test, several seconds (17 OOD scenes in `runs/2026-12-01_1510_survey_ood`; the slowest scene took 9.8 s to generate); a reachable goal costs a few hundredths of a second.
- Shortcut and prune costs about three times the search at 50 iterations, so its iteration count moves C2; the owner keeps 50 (`docs/DECISIONS.md`, 2026-12-01).
- The times of the first evaluation run (`runs/2026-12-01_1723_evaluation_development_rrt_connect`) come from one run on a machine that was loaded (a load average of about 2.7 at its start, read once and not stored with the run); they are a first baseline, not the numbers for C2, which need a run on a quiet machine.
- C2 asks for a median planning time of IL-Hybrid at least 5 times lower than that of RRT-Connect. With the median of that run, 0.289 s, IL-Hybrid has a median budget of about 0.058 s for sampling, check, repair and fallback together; the search of RRT-Connect alone takes 0.072 s at the median.
- The planning and generation times stored in the survey runs and in the dataset were taken under parallel load and are not benchmark timings; the shortcut measurement ran one query at a time on an otherwise quiet machine, but is one run on one machine.
- `mj_geomDistance` is wrong for a capsule whose axis passes through a box; the checker has its own test for this pair of shapes (`docs/DECISIONS.md`, 2026-11-30). The checker refuses any other collision shape. Reporting the issue upstream is in `docs/BACKLOG.md`.
- TOPP-RA (toppra 0.6.3) holds the limits at its gridpoints only; the post-processing plans for 98 % of the limits, checks every trajectory densely and slows one down that still exceeds a limit. A slowed trajectory is not time-optimal along its path.
- `runs/2026-11-30_1543_survey_ood_1_to_3_obstacles` is an unfinished run that was stopped by hand (marked `FAILED`). The stored runs of the earlier scene design cannot be read by the scripts of today; they are reproducible through the commits named in them.
- `mujoco.rendering.filament.renderer` of MuJoCo 4.0.1 does not import on Python 3.11, which the project supports; nothing in the library uses it.
