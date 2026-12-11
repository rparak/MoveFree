# MoveFree: imitation learning for collision-free motion planning in MuJoCo

![The three methods side by side on two scenes of the final test and one out-of-distribution scene: RRT-Connect, MoveFree-IL and MoveFree-IL-Hybrid, each with its planning time](docs/assets/methods.gif)

The three methods on the same scenes, each panel the stored path and timed trajectory of a run of the final evaluation, with its planning time: a test scene that all three solve, a test scene where MoveFree-IL finds no collision-free candidate and MoveFree-IL-Hybrid repairs one, and a scene of "OOD size and yaw", with a box larger and turned further than in training. The scenes are chosen by a rule, not by eye ([docs/DECISIONS.md](docs/DECISIONS.md), 2026-12-11). A sharper version is the video [docs/assets/methods.mp4](docs/assets/methods.mp4).

MoveFree is an open-source Python library that plans collision-free motions of a UR5e robot arm from a configuration A to a configuration B in MuJoCo. A model learns from demonstrations of a classical planner (imitation learning), and the project compares three planners on the same scenes:

| Method | What it does |
| --- | --- |
| RRT-Connect (baseline) | classical planner, no learning; also the expert that generates the demonstrations |
| MoveFree-IL (CVAE) | a CVAE generates N candidate paths in one forward pass; they are checked shortest first, and the shortest collision-free one is the path; nothing is repaired |
| MoveFree-IL-Hybrid (CVAE) | the candidates of MoveFree-IL; if none is free, RRT-Connect repairs the colliding stretches of the shortest one within a budget, and a full RRT-Connect search is the fallback |

MoveFree-IL (MSE) is the same planner with a regression model that predicts one path per scene, the baseline of the CVAE. In code and configs the methods are `rrt_connect`, `il` and `il_hybrid`.

The question is how much faster a learned model plans than RRT-Connect, and what success rate it keeps. Scope, methods, success criteria and the evaluation protocol are in [docs/PROJECT.md](docs/PROJECT.md).

> **Status: all five phases done.** MoveFree-IL-Hybrid solves every scene of the final test set that RRT-Connect solves, 16 times faster at the median; all five success criteria pass with every seed. The results are below, the status and every run in [docs/PROGRESS.md](docs/PROGRESS.md).

## Results

All numbers come from stored runs, named in the final report `runs/2026-12-11_1224_final_report` (`scripts/report_final.py` with `configs/report/final.yaml`), which checks every run against what it stands for and gives the verdicts on the success criteria of [docs/PROJECT.md](docs/PROJECT.md). The final test set has 1,000 scenes that no model and no choice of a setting has seen. Every learned method runs with three models, trained with seeds 0, 1 and 2; RRT-Connect runs with planner seeds 0, 1 and 2. A criterion passes only if every seed passes. The runs were made on one machine, an Apple Silicon Mac, with the PyTorch model on the CPU.

| Criterion | Verdict | Measured, seeds 0 / 1 / 2 |
| --- | --- | --- |
| C1 | pass | MoveFree-IL-Hybrid (CVAE) solved 1,000 of 1,000 test scenes with each model, as RRT-Connect did with each planner seed |
| C2 | pass | median planning time of MoveFree-IL-Hybrid 17.1 / 17.7 / 17.6 ms against 280 ms, the mean of the medians of RRT-Connect: 16.4 / 15.9 / 15.9 times lower; the repeat of the timed runs gives 16.5 / 15.8 / 15.9 |
| C3 | pass | MoveFree-IL (CVAE) with 16 candidates solved 87.1 / 85.3 / 87.1 % of the test scenes |
| C4 | pass | on the test split of the final dataset, per-sample success of the CVAE 49.9 / 43.2 / 42.2 % against 15.3 / 15.2 / 17.6 % of the MSE baseline; coverage of the homotopy classes that the expert found, 57.2 / 52.7 / 53.6 % against 9.5 / 9.6 / 11.5 % |
| C5 | pass | every run finished from a clean tree at a commit in the history, with its seed and, for a model, its training run and dataset; three pairs of repeated runs on 50 scenes give the same verdicts and the same paths |

![Success rate of every run with its 95 % Wilson interval on the final test and the two OOD sets](docs/assets/results_success.png)

Success rate of every run with its 95 % Wilson interval: p0 to p2 are the planner seeds of RRT-Connect, s0 to s2 the models. On the out-of-distribution sets, "OOD size and yaw" (larger boxes, turned further) and "OOD place" (the box nearer to the start or the goal), MoveFree-IL falls to 43–54 % and 65–72 %, and MoveFree-IL-Hybrid keeps the success rate of RRT-Connect: 991 of 1,000 and 1,000 of 1,000. The 9 scenes of "OOD size and yaw" that no method solves are also unsolved by RRT-Connect with 200,000 samples.

![Share of the test queries planned within a time, for every run on the final test](docs/assets/results_planning_time.png)

Planning time on the final test, the time to the geometric path; one line per run. MoveFree-IL-Hybrid takes 17–18 ms at the median; its tail is the queries that need a repair or the fallback to RRT-Connect (p95 88–212 ms).

![Success rate and median planning time of MoveFree-IL and MoveFree-IL-Hybrid along the number of candidates N](docs/assets/results_candidates.png)

The number of candidates N: more candidates raise the success rate of MoveFree-IL from 79 % at N = 8 to 92 % at N = 64 and cost about 4 ms; MoveFree-IL-Hybrid solves every scene at every N. A point per model, a line through their mean.

![Success rate of MoveFree-IL and MoveFree-IL-Hybrid along the share of the training scenes](docs/assets/results_training_scenes.png)

The size of the training set: the CVAE trained on 5,000, 10,000 and all 20,000 training scenes. MoveFree-IL rises from 75–77 % to 81–85 % and 85–87 %; MoveFree-IL-Hybrid solves every scene with each model.

![Training and validation loss and the validation any-of-8 rate over the epochs of the final CVAE and MSE models](docs/assets/training_history.png)

Training of the final models of seed 0: the loss (solid for training, dashed for validation) and the share of the validation scenes in which at least one of 8 paths succeeds, with the selected epoch dotted (CVAE epoch 48 of 75, MSE epoch 108 of 300). The two losses are not comparable: that of the CVAE reconstructs a path from its encoding and adds the weighted KL term. The MSE baseline predicts one path, often between the ways around the box, and stays below 20 %.

Further results in the report: the MSE model as a planner (MoveFree-IL (MSE), one candidate: 15.2–17.6 %), the coverage of the homotopy classes by 16 candidates (61–67 %), and the inference time of the CVAE, 0.19 ms per call for 16 candidates on the CPU and 0.8 ms with MPS. The status and every run are in [docs/PROGRESS.md](docs/PROGRESS.md).

## Requirements

- Python 3.11 or newer
- macOS on Apple Silicon (native arm64, no Rosetta) or Linux
- MuJoCo 4.0.1, installed from PyPI as a dependency. The version is pinned exactly: every stored result was made with it, and a later release is taken up only on purpose
- A C compiler: `toppra` is pinned to 0.6.3, which is built from source at install time (on macOS: `xcode-select --install`)
- [ffmpeg](https://ffmpeg.org) on the `PATH` only to regenerate the README assets: `scripts/make_readme_assets.py` writes the MP4 video with it and, without it, stops and leaves the assets as they are

## Install

```bash
git clone https://github.com/rparak/MoveFree.git
cd MoveFree
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

On Apple Silicon, check that the interpreter is native before installing; this must print `arm64`:

```bash
python -c "import platform; print(platform.machine())"
```

On Linux without a GPU, install the CPU build of PyTorch first to avoid downloading the CUDA packages. PyTorch is pinned in `pyproject.toml`, and the command takes the version from there:

```bash
pip install "$(python scripts/pinned_requirement.py torch)" --index-url https://download.pytorch.org/whl/cpu
```

## Quick start

Download the UR5e model. It comes from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), is pinned to a commit in `configs/robots/ur5e.yaml`, and lands in `third_party/`, which is not committed:

```bash
python scripts/fetch_models.py
```

Run the checks. The unit tests include a smoke test that loads the model in MuJoCo:

```bash
pytest tests/unit
ruff check . && ruff format --check .
```

Look at the robot in the MuJoCo viewer. On macOS the viewer must be started with `mjpython`, which is installed together with `mujoco`:

```bash
mjpython -m mujoco.viewer --mjcf=third_party/mujoco_menagerie/universal_robots_ur5e/scene.xml
```

Load the robot configuration in Python:

```python
from movefree.config import RobotConfig, load_config

robot = load_config("configs/robots/ur5e.yaml", RobotConfig)
print(robot.joint_names)
print(robot.joints[0].velocity_max)  # rad/s
```

Generate a random scene and check it for collisions:

```python
from pathlib import Path

import numpy as np

from movefree.collision import CollisionChecker
from movefree.config import CollisionConfig, RobotConfig, SceneConfig, load_config
from movefree.robots import RobotModel
from movefree.scenes import SceneGenerator, build_scene_model, encode_scene

root = Path(".")
robot = load_config("configs/robots/ur5e.yaml", RobotConfig)
scenes = load_config("configs/scenes/train.yaml", SceneConfig)
collision = load_config("configs/collision/checker.yaml", CollisionConfig)

generator = SceneGenerator(robot, scenes, collision, root)
scene = generator.generate(seed=0)  # the same seed always gives the same scene

model = build_scene_model(robot, scene.obstacles, root)
checker = CollisionChecker(model, RobotModel.from_model(model, robot), collision)
q_start, q_goal = np.array(scene.q_start), np.array(scene.q_goal)
print(checker.is_free(q_start), checker.is_free(q_goal))  # True True
print(checker.check_segment(q_start, q_goal))  # the direct motion is blocked
print(encode_scene(scene, generator.base_position).shape)  # (39,)
```

## Look at a scene and a planned path

`scripts/replay.py` generates a scene from a scene config and a seed, plans a path with RRT-Connect and shortcut and prune, and draws it in a dark scene: the solid robot at the start, a see-through ghost of the robot at the goal, the box, the floor, and the tool path in green with its waypoints. A ring marks the start of the path, a filled marker its goal, and an arrow on the path points toward the goal. The camera frames each scene on what it shows. `--raw-path` adds the raw search path as a thin grey line; `--class-colors` draws the path in the colour of its homotopy class (left, right, over, under) instead of green.

The path gets the post-processing of every method: a smooth spline through its waypoints and a timed trajectory along it. The line is the tool path of that spline. A path that gets no timed trajectory is drawn as it is after shortcut and prune, with a corner at every waypoint, and a warning says so.

![A planned motion of the UR5e around a box: the robot follows the timed trajectory from the start to the see-through robot at the goal](docs/assets/motion.gif)

One planned motion in a training scene, made by `--mode frames`: RRT-Connect finds a path around the box, shortcut and prune shorten it, a spline smooths it, and TOPP-RA times it within the velocity and acceleration limits of the robot. The green line is the tool path, with a ring at its start, markers at the waypoints and at the goal, an arrow that points toward the goal, and the see-through robot at the goal.

Still images, written to a new run folder under `runs/`:

```bash
python scripts/replay.py --mode image --name render_train --scene-seeds 7 8 --planner-seed 0
```

The motion as a sequence of frames, here for an out-of-distribution scene:

```bash
python scripts/replay.py --mode frames --name frames_ood --scenes configs/scenes/ood.yaml --scene-seeds 130005 --planner-seed 0
```

The motion in a viewer window, played in a loop until the window is closed:

```bash
mjpython scripts/replay.py --mode window --scene-seeds 8 --planner-seed 0   # macOS
python scripts/replay.py --mode window --scene-seeds 8 --planner-seed 0     # Linux
```

**macOS needs `mjpython` for the window.** The MuJoCo viewer must run on the main thread there, which the `mjpython` launcher arranges; it is installed together with `mujoco` into the same environment as `python` and takes the same arguments. With plain `python` the window mode stops with an error that says so. The offscreen modes (`image`, `frames`) and everything else run with plain `python` on both systems.

The motion that is played is the timed trajectory, in real time; a path without one is played at a constant joint-space speed along its straight segments, which is not a timed trajectory. Camera, lights, colours and the frame rate are set in `configs/viz/render.yaml`; `--frames-per-second` sets the frame rate for one run. Further options: `--direct-path` draws the straight joint-space motion on which the generator placed the box and reports where the box lies from it, a check of the scene generator; `--survey-run` writes still images of scenes of a finished scene survey into the folder of that survey; `--evaluation-run runs/<evaluation run>` draws the path and the timed trajectory that a run of `scripts/evaluate.py` stored for a scene, with the method, the model and the planner seed of that run, instead of planning again:

```bash
python scripts/replay.py --mode frames --name frames_evaluated --evaluation-run runs/<evaluation run> --scene-seeds 121005
```

![Training scene 8 with the straight joint-space motion from the start to the goal as a dashed line, and a faint robot on it that reaches into the see-through box](docs/assets/direct_path.png)

`--direct-path` on training scene 8, the scene of the animation above. Every scene is built around its direct motion: the generator places the box on the tool position of the configuration q(s) at a fraction s of the straight joint-space motion from the start to the goal. The dashed line is the tool path of that motion, the mark on it the tool position at q(s), here half way (s = 0.5), and the faint yellow robot stands at q(s). The box is drawn see-through in this mode. Measured from the finished scene: that tool position lies inside the box, at 0.22, 0.37 and −0.45 of its half extents from its center along thickness, width and height, and the robot at q(s) collides with the box, so the direct motion is blocked and the planner has to find a way around.

## Generate a dataset

A dataset holds expert paths for the scenes of a scene config: every scene is planned with several planner seeds, and every solved path is stored with its homotopy class, its scene seed and its planner seed. The scenes are split by scene seed, so no scene is in two sets.

The expert plans the paths of a dataset with a safety margin of 0.02 m, twice the 0.01 m with which paths are evaluated, so that a model that copies a path with a small error still passes the evaluation; this margin is for dataset generation only.

```bash
python scripts/generate_dataset.py --config configs/datasets/development.yaml --name development
```

This writes a new folder under `data/` with one line per query in `queries.jsonl`, the arrays of every split and, last, `manifest.json` with the content hash, the configuration, the git commit and the statistics. The arrays hold the waypoints of every path as it was planned; the number of waypoints of a target is chosen when a split is loaded, and a target keeps the waypoints of its path. An interrupted generation is continued with `--resume <folder>`; an existing dataset is never overwritten. Load a split in Python:

```python
from movefree.learning import load_split

# Every path, as targets of 16 waypoints.
train = load_split("data/<folder>", "train", waypoints=16)
# One path per class and scene.
one_each = load_split("data/<folder>", "train", waypoints=16, selection="one_per_class")
print(train.inputs.shape, train.targets.shape)  # (n, 39) (n, 16, 6)
```

## Train a model

`scripts/train.py` trains the model of a training config on a dataset. There are two models. The MSE baseline is a regression network that predicts one path per scene. The CVAE has a latent variable z next to the scene in the input of the same network: it returns one path for every draw of z, so several different paths per scene. A model predicts the inner waypoints of a path of K waypoints, and the start and the goal are copied from its input. When the data is loaded, every target is checked with the collision checker of the evaluation, and a target that fails ends the run before it starts. A check that passes leaves a record in `data/target_checks/`, so a later run with the same paths, configs, robot model and code does not check again.

A model is selected by its paths, not by its loss. Every few epochs it is asked for N candidate paths in every validation scene, and every path is judged by the function with which the benchmark judges the path of a planner: within the joint limits and collision-free at the margin of the evaluation. The stored model is that of the epoch with the highest any-of-N success rate, the share of validation scenes with at least one successful path; the shipped configs of the CVAE select only from the passes after the warm-up of its KL weight (`validation.selection_start`).

```bash
python scripts/train.py --config configs/training/mse.yaml --name train_mse_development
python scripts/train.py --config configs/training/cvae.yaml --name train_cvae_development
```

The run folder under `runs/` holds the selected model in `checkpoint.pt` (and the model after the last epoch in `checkpoint_last.pt`), with the normalization of its data and where it came from (training config, dataset, git commit, PyTorch version), the dataset it was trained on in `dataset_version.txt`, and in `metrics.json` the losses of every epoch, the rates of every validation pass and the validation of the selected model: per-sample and any-of-N success, the coverage of the homotopy classes that the expert found, per class, and the path length relative to the expert. On the CPU, two runs of one config on one machine, with the same number of threads, give the same model. The losses are in normalized units and are reported for information: the mean squared error, and for the CVAE also the KL divergence from the posterior of its latent variable to the prior, recorded apart with the weight it had in every epoch. Use a stored model in Python:

```python
import torch
from movefree.learning import load_checkpoint

model = load_checkpoint("runs/<folder>/checkpoint.pt", torch.device("cpu")).model
# x: the encoding of a scene (movefree.scenes.encode_scene). Up to n candidate paths;
# the MSE baseline has one, so read their number from the result.
paths = model.sample(x, n=8, seed=0)  # (m, 16, 6) with m <= n
```

To see why the paths of a stored model fail, analyze its run:

```bash
python scripts/analyze_model.py --run runs/<training run> --name analysis_mse_development
```

This writes a run of its own with every rate and its Wilson interval, on the validation scenes and on the training scenes, the success rate by the number of homotopy classes that the expert found in a scene, the reasons of the failures (joint limits, the box, the floor, the robot itself) with the smallest distance of the failed paths to the box, how far the paths leave the straight motion from start to goal against the paths of the expert, and the time of a validation pass by step. `--checkpoint last` analyzes the model after the last epoch instead of the selected one. For a CVAE the analysis also checks for posterior collapse, a model that ignores its latent variable: the KL divergence from the posterior to the prior by latent dimension, how far the samples of one scene are apart next to the paths of the expert, and how many homotopy classes they have. It reports what the decoder reaches when it is given the mean of the posterior of an expert path instead of a sample from the prior, and the any-of-N success rate for several numbers N of candidates with the time it takes to check them.

Several settings of a model, or several training seeds, are run from one tuning config: a base training config, values that are varied, and seeds. Every model is trained and analyzed as a stored run of its own, and a last run holds the table of all of them.

```bash
python scripts/tune.py --config configs/tuning/cvae_beta_latent.yaml --name grid_cvae
```

Before a low success rate is read as a property of a model, check the way from the dataset to the judge: a model that learns a few training scenes by heart must pass the validation on them. This proves that targets, normalization, path assembly and the scene of the validator fit together; that the model is given the box, and uses it, is part of the analysis above.

```bash
python scripts/check_overfit.py --name overfit_mse_development
```

How much of this is in the data itself is measured without a model: every pair of stored expert paths of a scene is averaged waypoint by waypoint and the mean path is judged like the path of a model, apart for the pairs within one homotopy class and for those across classes.

```bash
python scripts/measure_class_spread.py --name class_spread_development
```

The picture of what the baseline does wrong is made from its training run:

```bash
python scripts/render_mse_problem.py --run runs/<training run> --name mse_problem_development
```

It draws one validation scene with the path of the baseline and the paths of the expert on the left and on the right of the box, and plots how far the paths of the baseline leave the straight motion against the expert, apart for the scenes in which the expert found one class and for those in which it found several. The scene is chosen by a rule that is stored with the run (`configs/viz/mse_problem.yaml`), not by eye: the expert found both classes there, the path of the baseline has a link through the box, and of such scenes it is the one with the lowest seed.

## Benchmark a method

`scripts/evaluate.py` gives the planner of a method one query per scene of a scene set, with the time limit of 5 s, and judges every result itself: the path must start at the start, reach the goal and be collision-free for a checker that the evaluation builds, and the timed trajectory is checked for collisions and against the velocity and acceleration limits of the robot. The planning time is the time to the geometric path, by step; the time of the spline and of the time parametrization is reported apart from it. The same judge and post-processing serve all three methods; an evaluation config may hold a grid of settings and models, each run as a run of its own.

```bash
python scripts/evaluate.py --config configs/evaluation/development.yaml --name evaluation_development_rrt_connect
```

The run folder under `runs/` holds one line per query in `queries.jsonl`, the path and the timed trajectory of every query in `paths.npz`, and the metrics in `metrics.json`. The final report is made from named runs and gives the verdicts on the success criteria, with its figures:

```bash
python scripts/report_final.py --config configs/report/final.yaml --name final_report
python scripts/plot_results.py --report runs/<final report run> --config configs/viz/results.yaml --name results_figures
```

## Scenes and homotopy classes

Every scene has one box on the direct motion from start to goal, so every query needs a way around it. At the start and at the goal the robot keeps 0.02 m from the box, from the floor and between its own links. A survey plans 1,000 scenes with 5 planner seeds each and labels how the tool passes the box. The numbers and the runs are in [docs/PROGRESS.md](docs/PROGRESS.md).

![Shares of the homotopy classes among the raw RRT-Connect paths of the training and the OOD scenes](docs/assets/survey_passage_shares.png)

Shares of the homotopy classes among the raw RRT-Connect paths, before shortcut and prune: 1,000 scenes per set with 5 planner seeds each, from the stored survey runs.

![Number of scenes by the number of different homotopy classes among their five raw RRT-Connect paths](docs/assets/survey_distinct_classes.png)

Number of scenes by the number of different homotopy classes among their five raw RRT-Connect paths, one per planner seed, from the same survey runs. A scene with 0 classes was solved by no seed.

The figures and the animations of this README are regenerated from stored runs by `python scripts/make_readme_assets.py`; [docs/assets/assets.json](docs/assets/assets.json) records the runs and commits they came from.

## Configuration

All parameters live in YAML files under `configs/` and are loaded into typed, frozen dataclasses. Loading is strict: unknown keys, missing keys, wrong types and out-of-range values raise `movefree.config.ConfigError` with the file and the location of the entry. Units are radians, meters and seconds.

| File | Content |
| --- | --- |
| `configs/robots/ur5e.yaml` | MJCF path, model source, joint names, position, velocity and acceleration limits, start and goal ranges, collision model, reachability test, end effector |
| `configs/scenes/train.yaml` | in-distribution scenes: size, yaw and place of the box on the direct path from start to goal; clearance at start and goal; rejection of unreachable goals |
| `configs/scenes/ood.yaml` | out-of-distribution scenes "OOD size and yaw": larger boxes, turned further, at the places of training |
| `configs/scenes/ood_place.yaml` | out-of-distribution scenes "OOD place": the boxes of training, nearer to the start or the goal |
| `configs/scenes/train_middle.yaml` | the in-distribution scenes before phase 3, step 7, with the box at the middle of the direct path |
| `configs/collision/checker.yaml` | joint step of segment checks, safety margin, clearance cutoff |
| `configs/planners/rrt_connect.yaml` | planning time limit, RRT-Connect step length and iteration limit, shortcut iterations |
| `configs/planners/postprocessing.yaml` | the post-processing of every method: refits of the spline, TOPP-RA gridpoints and margin on the limits, time step of the limit check |
| `configs/datasets/development.yaml` | development dataset: scene config, planner seeds per scene, safety margin of the expert, waypoints per target, splits by scene seed |
| `configs/evaluation/development.yaml` | benchmark on the development test set: method, scene set, planner and post-processing configs, warm-up queries, tolerances of the judge |
| `configs/training/mse.yaml` | training of the MSE baseline: dataset and splits, waypoints per path K, paths used per scene (one per homotopy class by default), share of the training scenes, seed, device, network size, learning rate, batch size and epochs, the samples per scene and the frequency of the validation |
| `configs/analysis/model.yaml` | analysis of a stored model: level of the confidence intervals, bins of the smallest distance of a failed path to the box |
| `configs/viz/render.yaml` | rendered scenes: image size, camera, lights, colour palette, floor, path overlay, playback speed; the colours of plots |
| `configs/evaluation/final_test.yaml` | the final evaluation: the settings of every method (planner seed, N, repair budget) and the models; `final_ood_*.yaml` and `final_reproduction.yaml` are the same for the OOD sets and the reproduction of C5 |
| `configs/report/final.yaml` | the runs that the final report reads, by role |
| `configs/viz/results.yaml` | the figures of the results: colours of the methods and stages, scene sets, ablation curves |
| `configs/viz/readme_assets.yaml` | the stored runs that the README figures and animations are made from, the scenes of the methods animation, and the size and palette of the animations |

`configs/training/cvae.yaml` is the same for the CVAE, with the size of its latent variable, its encoder, and the weight of the KL term of its loss with its warm-up. Configs for the other planners are added in the phases that need them.

The PyTorch device is a value of the training config (`cpu`, `mps` or `cuda`), never a hard-coded choice. The default is `cpu`, which gives the same numbers on every run of a machine. There is no CUDA on Apple Silicon; use `cpu` or `mps` there. `cuda` is untested: the value is accepted, but nothing has been run on an NVIDIA GPU, where PyTorch documents that the deterministic algorithms that `scripts/train.py` asks for need the environment variable `CUBLAS_WORKSPACE_CONFIG`.

## Documentation

- [docs/PROJECT.md](docs/PROJECT.md): scope, methods, success criteria, evaluation protocol, phases
- [docs/PROJECT_STRUCTURE.md](docs/PROJECT_STRUCTURE.md): repository layout and engineering standards
- [docs/DECISIONS.md](docs/DECISIONS.md): decisions and their rationale
- [docs/PROGRESS.md](docs/PROGRESS.md): current status and measured results

## License

MoveFree is released under the [Apache License 2.0](LICENSE). Third-party components are listed in [NOTICE](NOTICE). The UR5e model is not part of this repository; it is downloaded from MuJoCo Menagerie and keeps its BSD 3-Clause license (copyright ROS Industrial Consortium) in `third_party/`.
