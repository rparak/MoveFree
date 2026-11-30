# MoveFree: imitation learning for collision-free motion planning in MuJoCo

MoveFree is an open-source Python library that plans collision-free motions of a UR5e robot arm from a configuration A to a configuration B in MuJoCo. A model learns from demonstrations of a classical planner (imitation learning), and the project compares three planners on the same scenes:

| Method | What it does |
| --- | --- |
| RRT-Connect | classical planner, no learning; also the expert that generates the demonstrations |
| IL | a CVAE generates the whole path in one forward pass; the path is only checked |
| IL-Hybrid | the learned path is checked and repaired locally by RRT-Connect, with a full fallback |

The question is how much faster a learned model plans than RRT-Connect, and what success rate it keeps. Scope, methods, success criteria and the evaluation protocol are in [docs/PROJECT.md](docs/PROJECT.md).

> **Status: pre-alpha, phase 2 (expert, dataset and benchmark) in progress.** The configuration loader, the model download, the random scene generator, the scene encoding, the collision checker, the RRT-Connect search, shortcut and prune, the homotopy labels and the scene survey work. The planner with the shared interface, the dataset pipeline, the spline and time parametrization, the benchmark and the models are not implemented yet; see [docs/PROGRESS.md](docs/PROGRESS.md).

## Requirements

- Python 3.11 or newer
- macOS on Apple Silicon (native arm64, no Rosetta) or Linux
- MuJoCo 4.x, installed from PyPI as a dependency
- A C compiler: `toppra` is pinned to 0.6.3, which is built from source at install time (on macOS: `xcode-select --install`)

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

On Linux without a GPU, install the CPU build of PyTorch first to avoid downloading the CUDA packages:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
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

## Configuration

All parameters live in YAML files under `configs/` and are loaded into typed, frozen dataclasses. Loading is strict: unknown keys, missing keys, wrong types and out-of-range values raise `movefree.config.ConfigError` with the file and the location of the entry. Units are radians, meters and seconds.

| File | Content |
| --- | --- |
| `configs/robots/ur5e.yaml` | MJCF path, model source, joint names, position, velocity and acceleration limits, start and goal ranges, collision model, reachability test, end effector |
| `configs/scenes/train.yaml` | in-distribution scenes: size, yaw and place of the box on the direct path from start to goal; rejection of unreachable goals |
| `configs/scenes/ood.yaml` | out-of-distribution scene ranges |
| `configs/collision/checker.yaml` | joint step of segment checks, safety margin, clearance cutoff |
| `configs/planners/rrt_connect.yaml` | planning time limit, RRT-Connect step length and iteration limit |

Configs for the other planners and for training are added in the phases that need them.

The PyTorch device will be a value in the training config (`cpu`, `mps` or `cuda`), never a hard-coded choice. There is no CUDA on Apple Silicon; use `cpu` or `mps` there.

## Documentation

- [docs/PROJECT.md](docs/PROJECT.md): scope, methods, success criteria, evaluation protocol, phases
- [docs/PROJECT_STRUCTURE.md](docs/PROJECT_STRUCTURE.md): repository layout and engineering standards
- [docs/DECISIONS.md](docs/DECISIONS.md): decisions and their rationale
- [docs/PROGRESS.md](docs/PROGRESS.md): current status and measured results

## License

MoveFree is released under the [Apache License 2.0](LICENSE). Third-party components are listed in [NOTICE](NOTICE). The UR5e model is not part of this repository; it is downloaded from MuJoCo Menagerie and keeps its BSD 3-Clause license (copyright ROS Industrial Consortium) in `third_party/`.
