# Project Status
Updated: 2026-11-30

## Current phase
Phase 2 – Expert, dataset and benchmark (in progress on the branch `phase-2-expert-dataset`; waiting for the owner's decision on the near range of the OOD scenes)

## Phases
| Phase | Status | Note |
|---|---|---|
| 0. Setup | done | CI is green on ubuntu-latest and macos-latest for `main` at `82d8d61` |
| 1. Scene and collision checker | done | merged into `main` by pull request #1 (`d59985c`) |
| 2. Expert, dataset and benchmark | in progress | done: RRT-Connect, shortcut and prune, homotopy labels, run folders, scene survey and its analysis. Open: (1) the homotopy class distribution is measured on raw search paths (see "Scene surveys"); it is measured again on the dataset, whose paths are shortened; (2) every timed trajectory is checked densely against the velocity and acceleration limits; TOPP-RA uses the interpolation constraint discretization, a configurable gridpoint count and an optional safety margin on the limits, all set in `configs/planners/`; a unit test fails if a timed trajectory exceeds a limit |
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

## Scene surveys (phase 2)
Raw RRT-Connect paths before shortcut and prune; 1,000 scenes (seeds 0–999) with 5 planner seeds each, no time limit, 20,000 samples per search. The Left / Right / Over shares are the labels of the nearest obstacle; the class of a path is the tuple of labels over all obstacles, and the last count column gives the scenes with 2 or more distinct tuples. Every scene was solved either by all five seeds or by none.

| Scene config | Queries solved | Scenes solved | Left | Right | Over | Scenes with 2 or more classes | Run |
|---|---|---|---|---|---|---|---|
| train, 1 obstacle | 5,000 of 5,000 | 1,000 | 32.5 % | 33.6 % | 33.9 % | 368 | `runs/2026-11-30_1525_survey_train_1_obstacle` |
| train, 1–3 obstacles | 5,000 of 5,000 | 1,000 | 36.0 % | 35.7 % | 28.3 % | 417 | `runs/2026-11-30_1525_survey_train_1_to_3_obstacles` |
| OOD, 1 obstacle | 4,005 of 5,000 | 801 | 21.9 % | 21.9 % | 56.3 % | 293 | `runs/2026-11-30_1526_survey_ood_1_obstacle` |
| OOD, 1–3 obstacles | 3,555 of 5,000 | 711 | 20.7 % | 24.7 % | 54.6 % | 277 | `runs/2026-11-30_1730_survey_ood_1_to_3_obstacles` |

OOD, 1 obstacle, by the distance of the plate from the base (`runs/2026-11-30_1749_analysis_ood_1_obstacle`):

| Distance | Scenes | Solved | Left | Right | Over |
|---|---|---|---|---|---|
| 0.25–0.30 m | 175 | 83 (47.4 %) | 14.9 % | 21.0 % | 64.1 % |
| 0.30–0.35 m | 237 | 130 (54.9 %) | 19.7 % | 13.7 % | 66.6 % |
| 0.60–0.65 m | 299 | 299 (100 %) | 22.5 % | 19.1 % | 58.4 % |
| 0.65–0.70 m | 289 | 289 (100 %) | 24.2 % | 28.7 % | 47.1 % |

The unsolved scenes, tested for a path of the first two joints alone from start to goal (base and shoulder joint, which move the shoulder and the upper arm; cells of 1°). "No path exists" is a proof up to the exactness of the distances (`docs/DECISIONS.md`, 2026-11-30):

| Survey | Unsolved scenes | No path to the goal configuration exists | of these: goal pose connected a full turn away | Nothing proven | Run |
|---|---|---|---|---|---|
| OOD, 1 obstacle | 199 | 167 | 146 | 32 | `runs/2026-11-30_1749_analysis_ood_1_obstacle` |
| OOD, 1–3 obstacles | 289 | 239 | 192 | 50 | `runs/2026-11-30_1802_analysis_ood_1_to_3_obstacles` |

- All unsolved scenes have their nearest plate in the near range (0.25–0.35 m); in both surveys every scene of the far range (0.60–0.70 m) is solved.
- The 801 solved scenes of the 1-obstacle survey all pass the test, as they must.
- No start or goal is closer to an obstacle than the safety margin: the smallest clearance is 0.01003 m in both analyses.

## Done in the last session
- Process: branch `phase-2-expert-dataset`; a second CI job runs the integration tests on pull requests to `main`; a unit test fails if `docs/support-chat.md` is out of date; the reviewer agent runs after each module, and each reviewed increment is a commit.
- `movefree.planning.rrt_connect`: bidirectional search on the shared collision checker, with `configs/planners/rrt_connect.yaml`; a found path is a pure function of the seed; searches for surveys and datasets run without a time limit and end at the iteration limit.
- `movefree.planning.shortcut_and_prune`: prune, 50 iterations of random shortcuts, prune; every segment of the result has passed the checker as exactly that segment.
- `movefree.bench.homotopy`: labels left, right and over from the tool path seen from above.
- `movefree.bench.runs`: run folders with configuration, git commit, a hash of uncommitted changes and environment; nothing is overwritten.
- `scripts/survey_scenes.py`: solvability and homotopy classes of a scene config; every query is written to disk when it finishes, and `--resume` continues an unfinished run with the code that started it.
- `scripts/analyze_survey.py` and `movefree.bench.reachability`: a survey by obstacle distance, and a proof that a goal configuration cannot be reached when the links moved by the first joints cannot get there.
- Four surveys and two analyses, see "Scene surveys".
- Reviews by the reviewer agent after every module. Findings that changed the result: the iteration limit was never reached before the time limit; a survey kept running after Ctrl-C and could hang; a run could be resumed by two processes; the reachability proof holds for the goal as joint angles, not for the goal pose.

## Next step
- Owner: decide what to do with the near range of the OOD scenes; `configs/scenes/ood.yaml` is unchanged until then. Options that were proposed:
  - A: keep the scenes as they are and report OOD results with the unreachable goals in them;
  - B: keep the ranges, and let the scene generator reject a start and goal pair whose goal is proven unreachable;
  - C: treat the goal as a pose, so that a planner may end a full turn away from the given joint angles; this changes the task and the planner interface of `docs/PROJECT.md`;
  - D: drop the near range, or keep it with smaller plates.
- Then: the planner with the shared interface `plan(q_start, q_goal, scene, time_budget)` on top of the search and shortcut and prune; dataset generation with manifest, resampling to K waypoints and the query-log pattern of the survey; the homotopy distribution of the dataset; spline and TOPP-RA with the limit check; the benchmark script.
- Before the benchmark: measure the number of shortcut iterations again by a script into a stored run and fix it (`docs/DECISIONS.md`, 2026-11-30).
- The experiments skill of `docs/PROJECT_STRUCTURE.md`, section 5, is due in this phase and not written yet.
- `docs/PROJECT.md` still says that solvability can be measured once the planner exists; to be updated together with the decision on the OOD ranges.

## Known issues
- For 167 of the 412 OOD scenes with the plate in the near range (1 obstacle; 239 of 631 with 1–3) it is proven that no path to the goal joint angles exists, because the plate cuts the way of the shoulder and the upper arm (see "Scene surveys"). With the ranges as they are and the goal given as joint angles, no method can exceed 83.3 % on these 1,000 scenes with 1 obstacle and 76.1 % with 1–3; RRT-Connect reached 80.1 % and 71.1 %. An RRT-Connect query on such a scene runs to its limit.
- A further 32 of the unsolved OOD scenes with 1 obstacle (50 with 1–3) were not solved within 20,000 samples, and whether a path exists is unknown.
- In about 60 % of the in-distribution scenes all five planner seeds give the same homotopy class (632 of 1,000 with 1 obstacle, 583 with 1–3, where the class is the tuple over all obstacles). Over the whole survey the nearest-obstacle labels are roughly balanced (28–36 % each), but several classes for one scene, which the CVAE is meant to learn, occur in the smaller part of the scenes. Measured on raw paths; to be measured again after shortcut and prune.
- Shortcut and prune costs several times the search itself, so its iteration count moves C2. The value of 50 comes from a throwaway measurement, not from a stored run.
- The planning times stored in the survey runs were taken under parallel load (10 worker processes in the first three surveys; the later run does not store its worker count) and are not benchmark timings.
- `mj_geomDistance` is wrong for a capsule whose axis passes through a box; the checker has its own test for this pair of shapes (`docs/DECISIONS.md`, 2026-11-30). The checker refuses any other collision shape. Reporting the issue upstream is in `docs/BACKLOG.md`.
- Ad-hoc TOPP-RA runs (toppra 0.6.3, default settings) exceeded the acceleration limit by several percent, and the velocity limit slightly, between grid points; the resulting requirement is in the phase 2 row of the phase table.
- `configs/scenes/train.yaml` and `configs/scenes/ood.yaml` still use 1 obstacle; the surveys with 1–3 obstacles override the count on the command line.
- The CI cache of the robot model serves only later runs of the same pull request (`docs/DECISIONS.md`, 2026-11-30).
- `runs/2026-11-30_1543_survey_ood_1_to_3_obstacles` is an unfinished run that was stopped by hand (marked `FAILED`); `runs/2026-11-30_1730_survey_ood_1_to_3_obstacles` replaces it. The first three surveys store their queries in `scenes.json`, the later runs in `queries.jsonl`.
