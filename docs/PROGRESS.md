# Project Status
Updated: 2026-11-30

## Current phase
Phase 2 – Expert, dataset and benchmark (in progress on the branch `phase-2-expert-dataset`; the scene design was changed to query first with one box on the direct path, the owner confirmed the box ranges, and the surveys of the new scenes are the next step)

## Phases
| Phase | Status | Note |
|---|---|---|
| 0. Setup | done | CI is green on ubuntu-latest and macos-latest for `main` at `82d8d61` |
| 1. Scene and collision checker | done | merged into `main` by pull request #1 (`d59985c`) |
| 2. Expert, dataset and benchmark | in progress | done: RRT-Connect, shortcut and prune, homotopy labels with over and under, run folders, scene survey and its analysis, the reachability test, the query-first scene generator. Open: (1) the surveys of the new scenes (see "Next step"); the homotopy class distribution is measured on raw search paths and again on the dataset, whose paths are shortened; (2) every timed trajectory is checked densely against the velocity and acceleration limits; TOPP-RA uses the interpolation constraint discretization, a configurable gridpoint count and an optional safety margin on the limits, all set in `configs/planners/`; a unit test fails if a timed trajectory exceeds a limit |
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
Surveys of the current scene design (query first, one box on the direct path) do not exist yet.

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
- Process: branch `phase-2-expert-dataset`; integration tests in CI on pull requests to `main` and on pushes to `main`; a unit test fails if `docs/support-chat.md` is out of date; the reviewer agent runs after each module, and each reviewed increment is a commit.
- `movefree.planning.rrt_connect` and `movefree.planning.shortcut_and_prune`; `movefree.bench.homotopy` with the labels left, right, over and under; `movefree.bench.runs` (run folders); `scripts/survey_scenes.py` (every query written at once, `--resume`, `--unsolved-scenes-of` with `--max-iterations`); `scripts/analyze_survey.py`.
- Four surveys and two analyses of the earlier scenes, see "Scene surveys". They showed that about half of the OOD scenes with a plate near the base had a goal that cannot be reached, and that in about 60 % of the in-distribution scenes all five planner seeds took the same class.
- `movefree.collision.reachability`: proof that a goal cannot be reached, by a lazy search from the start toward the goal in the free space of the first joints (2 joints of the UR5e, cells of 1°).
- Option B (reject unreachable goals, keep the obstacles) was built, reviewed and committed, and replaced the same day, because in the near range a rejected goal usually ended in new obstacles.
- New scene design, decided by the owner: `movefree.scenes.SceneGenerator` draws start and goal first, requires their direct motion to be free without the obstacle, and places one box on the tool position of that motion; goals that are proven unreachable are rejected; every rejection is counted by reason and stored with the survey. Scenes with 1–3 obstacles and the goal as a pose are in `docs/BACKLOG.md`.
- Reviews by the reviewer agent after every module. Findings that changed the result: the iteration limit was never reached before the time limit; a survey kept running after Ctrl-C and could hang; a run could be resumed by two processes; the reachability proof holds for the goal as joint angles, not for the goal pose; option B redrew the obstacles; a start or goal above the box made every path "over".

## Next step
- The train and OOD surveys (1,000 scenes with 5 planner seeds each) and their analysis on the clean tree, as stored runs, and the report: scenes solved, rejection counts by reason, generation time per scene, the shares of left, right, over and under, the scenes with 2 or more classes, the distribution of the kept box sizes against the configured ranges, and the reachability result, the box size and the place on the motion of every unsolved scene. No dataset is generated before that report.
- Then: the planner with the shared interface `plan(q_start, q_goal, scene, time_budget)` on top of the search and shortcut and prune; dataset generation with manifest, resampling to K waypoints and the query-log pattern of the survey; the homotopy distribution of the dataset; spline and TOPP-RA with the limit check; the benchmark script.
- Before the benchmark: measure the number of shortcut iterations again on the new scenes by a script into a stored run and fix it (`docs/DECISIONS.md`, 2026-11-30).
- The experiments skill of `docs/PROJECT_STRUCTURE.md`, section 5, is due in this phase and not written yet.

## Known issues
- Nothing about the new scenes is measured in a stored run yet.
- Size skew: when a box touches the start or the goal, only its size is drawn again, so the kept box sizes are not uniform over their configured ranges but lean toward the sizes that fit; this matters most for the large OOD boxes. The owner accepted the redraw scheme as it is (`docs/DECISIONS.md`, 2026-11-30); the analysis of a survey stores the distribution of the kept sizes, so the skew is measured, not removed.
- A goal that is proven unreachable costs about as much to prove as measuring the whole grid of the reachability test, several seconds; a reachable goal costs a few hundredths of a second (`docs/DECISIONS.md`, 2026-11-30, throwaway timing).
- Shortcut and prune costs several times the search itself, so its iteration count moves C2. The value of 50 comes from a throwaway measurement on the earlier scenes, not from a stored run.
- The planning times stored in the survey runs were taken under parallel load and are not benchmark timings.
- `mj_geomDistance` is wrong for a capsule whose axis passes through a box; the checker has its own test for this pair of shapes (`docs/DECISIONS.md`, 2026-11-30). The checker refuses any other collision shape. Reporting the issue upstream is in `docs/BACKLOG.md`.
- Ad-hoc TOPP-RA runs (toppra 0.6.3, default settings) exceeded the acceleration limit by several percent, and the velocity limit slightly, between grid points; the resulting requirement is in the phase 2 row of the phase table.
- `runs/2026-11-30_1543_survey_ood_1_to_3_obstacles` is an unfinished run that was stopped by hand (marked `FAILED`). The stored runs of the earlier scene design cannot be read by the scripts of today; they are reproducible through the commits named in them.
- `scipy` is a dependency that the library does not import at present (the spline will); only a test uses it.
