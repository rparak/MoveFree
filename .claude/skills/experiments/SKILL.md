---
name: experiments
description: Procedure for every MoveFree run whose result is kept or reported - scene surveys, dataset generation, training, evaluation, ablations, timing measurements and the figures made from them. Use before starting such a run, when choosing which dataset or scene set to use, when a result is entered in docs/PROGRESS.md, and whenever a number is about to be quoted that should come from a stored run.
---

# Experiments

How to make a result that can be cited: a stored run from known code, on the right scenes, with the right margins, measured in a way that means what the report says. Conventions for code are in `CLAUDE.md`; scope, criteria C1-C5 and the evaluation protocol are in `docs/PROJECT.md`; decisions are in `docs/DECISIONS.md`. This skill is the procedure.

## 1. What counts as a result

A number may be reported only if it comes from a **stored run** or a **dataset manifest**. Anything else is a throwaway measurement: it may guide a decision, and it is called "throwaway" wherever it is written down.

- Experiments run only through `scripts/`; outputs go only to `runs/`, `data/` and `docs/assets/`.
- A run or a dataset is never overwritten. A new attempt gets a new folder.
- Every source of randomness has an explicit seed, which the run records.

## 2. Stored runs

A script creates its run folder itself (`movefree.bench.runs.create_run`): `runs/<YYYY-MM-DD_HHMM>_<name>/` with `config.yaml` (the resolved configs, not their paths), `git_commit.txt` (the commit, and whether the work tree differed from it), `environment.json`, the outputs of the script and, written last, `metrics.json`.

- A folder without `metrics.json` is unfinished. It is not cited; scripts that can resume say so (`--resume`), the others are started again under a new name.
- A run that is cited comes from a **clean work tree**. Check `git_commit.txt`: its second line must read `work tree clean`.
- A script that builds on another run (a resumed survey or dataset, a long search on the unsolved scenes of a survey) refuses to run from other code than that run was made with. Run it from that commit.

To make a stored run while the main tree is being edited, use a clean checkout of the commit:

```bash
git worktree add --detach <dir> <commit>
cp -R third_party <dir>/            # the robot model is not in git
cd <dir> && PYTHONPATH=<dir>/src python scripts/<script>.py ... --runs-dir <repo>/runs
git worktree remove --force <dir>   # afterwards
```

`<dir>` lies outside the repository. Dataset generation takes `--data-dir <repo>/data` the same way.

## 3. Scenes, margins and seed ranges

| What | Value | Where |
|---|---|---|
| Clearance of a scene at start and goal (box, floor, robot itself) | 0.02 m | `endpoint_clearance`, `configs/scenes/*.yaml` |
| Safety margin of evaluation, of the RRT-Connect baseline, of IL-Hybrid repair and fallback, and of scene surveys | 0.01 m | `configs/collision/checker.yaml` |
| Safety margin of the expert that plans a dataset | 0.02 m, dataset generation only | `expert_safety_margin`, `configs/datasets/*.yaml` |
| Development scenes | `development_v2` on `configs/scenes/train.yaml`: train 40,000-59,999, validation 60,000-60,999 (100 to select, 900 to report), development test 61,000-61,999, 20 planner seeds; before phase 3, step 7, seeds 0-999 of `configs/scenes/train_middle.yaml` (the box at the middle of the motion) | `configs/datasets/development_v2.yaml` |
| OOD development sets | seeds 0-999 of `configs/scenes/ood.yaml` ("OOD size and yaw") and `configs/scenes/ood_place.yaml` ("OOD place"); as datasets with expert paths (5 planner seeds) for judging a model, until phase 4 | `configs/evaluation/ood_*.yaml`, `configs/datasets/ood_*_development.yaml` |
| Development split before step 7, by scene | train 0-699, validation 700-799, test 800-999; 5 planner seeds per scene | `configs/datasets/development.yaml` |
| Development test set of the benchmark | the 1,000 scenes 61,000-61,999, planner seed 0 (before step 7: the 200 scenes 800-999 of `configs/evaluation/development.yaml`) | `configs/evaluation/development_v2.yaml` |
| Final dataset | train 100,000-119,999, validation 120,000-120,999 (300 to select, the other 699 with an expert path to report), test 121,000-121,999, 20 planner seeds: `data/2026-12-06_0818_final` | `configs/datasets/final.yaml`, `configs/tuning/final/` |
| Scenes of the choice of N and the repair budget (phase 4) | the 700 report scenes 120,300-120,999 of the final validation split, as a plain scene set (scene 120406 included); the grid of settings and the three final CVAE models | `configs/evaluation/choice_validation.yaml` |
| Final OOD sets | "OOD size and yaw" 130,000-130,999, "OOD place" 140,000-140,999; datasets with expert paths `data/2026-12-06_1400_ood_size_yaw_final`, `data/2026-12-06_1407_ood_place_final` | `configs/datasets/ood_*_final.yaml`, `configs/evaluation/final_test.yaml`, `configs/evaluation/ood_*_final.yaml` |

- Develop on `development_v2`, its 1,000-scene development test and the OOD development sets. The final sets are generated (2026-12-06). The final test split and the final OOD sets stay untouched until phase 5: no model is analyzed or judged on them, no RRT-Connect evaluation runs on them, and only the counts of their generation and the caps of their surveys are reported before then (`docs/DECISIONS.md`, 2026-12-06). The final training is reported on the report scenes of the final validation split.
- A scene is a pure function of its seed, the scene config, the robot config and the collision config. Changing any of them changes the scenes: surveys, datasets and evaluation sets are then made again, and the old ones are marked superseded, not deleted.
- Scenes that RRT-Connect does not solve and that are not proven unsolvable stay in the sets and count as failures of every method. Their number caps the success rate; report the cap with the result.

## 4. Scene surveys

```bash
python scripts/survey_scenes.py --name survey_train --scene-count 1000 --planner-seeds 5
python scripts/survey_scenes.py --name survey_ood --scenes configs/scenes/ood.yaml --scene-count 1000 --planner-seeds 5
python scripts/analyze_survey.py --run runs/<survey> --name analysis_<set> --distance-edges ... --reachability unsolved
python scripts/survey_scenes.py --name long_search_<set>_unsolved --unsolved-scenes-of runs/<survey> --planner-seeds 5 --max-iterations 200000
python scripts/replay.py --mode image --survey-run runs/<survey> --scene-seeds ... --planner-seed 0 --raw-path
```

A survey counts the homotopy classes of the **raw** search paths, planned at the evaluation margin. The classes of the expert's paths after shortcut and prune are reported with the dataset. Run a survey before a dataset whenever the scenes changed.

## 5. Datasets

```bash
python scripts/generate_dataset.py --config configs/datasets/development.yaml --name development
python scripts/generate_dataset.py --resume data/<folder>      # same commit as the start
```

- Datasets are made only by this script. The folder `data/<date>_<name>/` holds the query log, one file of arrays per split and `manifest.json`, which is written last: content hash of the arrays, config, git commit, both margins, statistics.
- A dataset stores every solved path with its waypoints, its homotopy label and its seeds. The targets of K waypoints are made at load time: `load_split(folder, split, waypoints=K, selection="one_per_class" | "shortest_per_class" | "all")`; K and the selection belong to the training config. `one_per_class` is the default of both models: one path per homotopy class and scene, the one with the lowest planner seed. The other two are for one comparison each.
- A training run reads its data through `movefree.learning.load_training_data`, which checks every target with the checker of the evaluation (0.01 m) for the configured K and ends with an error if one fails. Do not load targets for training another way. A check that passes leaves a record in `data/target_checks/`, keyed by the paths, the configs, the robot model and the code, and is not made again for the same key; `metrics.json` of a training run says whether a check was reused. Deleting a record only costs the next run its check.
- Every run that uses a dataset records its folder name and its content hash.
- Read the manifest before using a dataset: queries solved, scenes without a path, class shares, the share of targets that pass the evaluation check.

## 6. Evaluation

```bash
python scripts/evaluate.py --config configs/evaluation/development.yaml --name evaluation_development_<method>
```

- Evaluation runs only through this script. Methods are compared by their runs on the **same** scenes, judge and post-processing; only the method and its planner config differ. An evaluation config may name planner settings and trained models: `--setting <name> --model <name>` runs one of them, and the run stores both names with the resolved planner config (`configs/evaluation/choice_validation.yaml`).
- The evaluation judges every result itself, with its own checker at the evaluation margin. A query succeeds if its path is valid and its planning time is within the 5 s limit. A valid path after the limit is a failure and is counted apart. A planner that raises an exception fails that query only; the exception is logged with its traceback and counted apart. State both counts prominently in any report, also when they are zero.
- Planning time is the time to the geometric path, reported by step. Post-processing time (spline, TOPP-RA) is reported apart from it. The first queries of a run are warm-up and are left out of the timing statistics.

## 7. Timing runs need a quiet machine

A time that is reported for a criterion (C2) or as a baseline comes from a run on a machine that does nothing else.

1. Nothing else runs: no agent, no test suite, no survey or dataset generation, no rendering. Close what can be closed.
2. `scripts/evaluate.py` stores the load average at the start and the end of a run (`metrics.json`, `load_average`). With `--max-load <threshold>` a run does not start above the threshold and exits with code 3, and a run stores the threshold it was given; for the runs of the choice of phase 4 the threshold is the 1-minute load of the machine at rest plus 0.5, and a run that starts above it is repeated (`docs/DECISIONS.md`, 2026-12-07). Write the load into `docs/PROGRESS.md` with the result.
3. One process, one query at a time, as `scripts/evaluate.py` and `scripts/measure_shortcut.py` do. Times taken by parallel workers (surveys, dataset generation) are never benchmark timings.
4. One run on one machine is said to be that. A time that decides a criterion is repeated.

## 8. Agents and background work

- Agents run **one at a time**, never in parallel.
- No agent runs while a timing run runs.
- A long job that is not a timing run (survey, dataset, rendering) may run in the background from a clean checkout while one agent reviews or while the main tree is edited.
- Work that an agent has not reviewed is committed apart as `WIP: pending review`, with the open points in `docs/PROGRESS.md`.

## 9. Training (from phase 3)

```bash
python scripts/train.py --config configs/training/mse.yaml --name train_mse_<what>
```

- The run folder holds `checkpoint.pt` (the selected model, with its normalization, validation rates, training config, dataset name and hash, git commit and PyTorch version), `dataset_version.txt` and, last, `metrics.json`: every epoch, the rates of every validation pass, the full validation of the selected model with the outcome of every scene, and the times. Read a model back with `movefree.learning.load_checkpoint`.
- A model is validated on its paths (`movefree.learning.Validator`), judged by `movefree.bench.evaluation.path_is_valid`, the judge of the benchmark; do not write a second check. Every validation scene counts once. Report the any-of-N success rate (N from the config, 8), the per-sample success rate, the class coverage per class ("under" in particular) and the path length relative to the expert. For C4 report the MSE baseline against the CVAE at n = 1 and at n = N.
- The model is selected by the any-of-N rate, then the per-sample rate, then the earlier epoch. The selected rate is the best of many passes on 100 validation scenes and is optimistic; a result is the rate on scenes that the selection did not see.
- A loss is a mean squared error in normalized units. It is reported for information and never as the result of a model.
- Report the numbers of a model from `python scripts/analyze_model.py --run runs/<training run> --name analysis_<what>`, which writes a run of its own: every rate with its Wilson interval (95 %, `configs/analysis/model.yaml`), on the validation and on the training scenes; the success by the number of classes of the expert; the failure reasons with the distance to the box; the time of a validation pass by step. A rate without its interval is not reported: 100 validation scenes are few. `--checkpoint last` analyzes the model after the last epoch (`checkpoint_last.pt`).
- Before a low success rate is blamed on a model, run `python scripts/check_overfit.py --name overfit_<what>` (`configs/analysis/overfit.yaml`): the model learns a few one-class training scenes by heart and must pass the validation on them. A rate clearly below 1 there means a fault between the dataset and the judge; stop and find it. The check covers the output side only (a few scenes are learned by heart without the obstacle too); the analysis of a stored model reports what the network is given and whether its path depends on the box (`inputs` in its metrics).
- The picture of the MSE problem comes from `python scripts/render_mse_problem.py --run runs/<training run of the baseline> --name mse_problem_<what>`: its scene is chosen by the rule of `configs/viz/mse_problem.yaml` (the expert found "left" and "right", the path of the model has a link through the box, the lowest scene seed), never by eye; the run records the rule, every scene that qualifies and the chosen one. A script reads a training run back with `movefree.learning.load_trained_run`.
- What averaging costs with a given expert is measured without a model: `python scripts/measure_class_spread.py --name class_spread_<what>` (`configs/analysis/class_spread.yaml`) averages every pair of stored paths of a scene and judges the mean, within a class and across classes, per split. In the owner's words the share of valid means within a class "tells us how much a model can lose by averaging inside a class, which bounds what the CVAE decoder can reach with this expert". The pairs of a scene share its paths, so the cases of an interval are scenes, not pairs; report the share over the pairs together with the mean share per scene, which can differ much for a small class.
- Several settings or seeds are run through `python scripts/tune.py --config configs/tuning/<what>.yaml --name <name>`: a base training config, fixed values, a grid and seeds in YAML, one stored training run and one analysis run per model, one after the other, and a run with the table of all of them (mean and range over the seeds). Do not rank two settings whose Wilson intervals overlap; 100 validation scenes are few. The analysis of a CVAE also reports its decoder at the mean of the posterior of the expert paths (what it reaches when it is told which path is meant, against its samples from the prior) and the any-of-N success for the numbers of candidates of `configs/analysis/model.yaml`, with the time of their check.
- Train on the development dataset first.
- CVAE (`configs/training/cvae.yaml`): its loss is the mean squared error plus `weight * KL / D` (KL in nats, D predicted values per path), and `metrics.json` records the reconstruction, the KL and the weight of every epoch. Watch for posterior collapse: the analysis of a CVAE run reports under `latent` the KL by latent dimension, how far the samples of one scene are apart next to the paths of the expert, and the classes they have; the class coverage is among the rates. Report the CVAE next to the MSE baseline at n = 1 (its per-sample success rate) and at n = N (any-of-N).
- The device (`cpu` by default), K, the path selection, the share of the training scenes and the seed are values of the training config (`configs/training/<model>.yaml`), and the run records them with the dataset version. A source of randomness takes its seed from `movefree.learning.stream_seed(seed, name)`.
- A model predicts the K − 2 inner waypoints; a path is built with `movefree.learning.paths_from_outputs`, which copies the start and the goal from the raw input.

## 10. Reporting

- A measured result enters `docs/PROGRESS.md` by its criterion ID, with the run folder it came from. A result that belongs to no criterion (a baseline, a survey) gets its own section, with its run.
- Say over which queries a statistic is taken (all, or all but the warm-up queries), and say what a run did not measure.
- Figures of the README are made only by `scripts/make_readme_assets.py` from the stored runs that `configs/viz/readme_assets.yaml` names; `docs/assets/assets.json` records the runs and their commits.
- Then follow the session end of the project-manager skill.
