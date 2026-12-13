# MoveFree: imitation learning for collision-free motion planning in MuJoCo

MoveFree plans collision-free motions for a UR5e robot arm in MuJoCo. A CVAE trained on the paths of a classical planner proposes paths in one pass; when none is free, RRT-Connect repairs one.

![MoveFree-IL-Hybrid (CVAE) on nine scenes at once: the robot moves from its start to the see-through ghost at its goal, along a green line around a grey box](docs/assets/hero.gif)

MoveFree-IL-Hybrid (CVAE) on nine scenes chosen by a stated rule, including out-of-distribution scenes, two repairs and one fallback; see [docs/SPEC.md](docs/SPEC.md).

## How it works

<picture>
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/diagram.svg">
  <img alt="Training offline: RRT-Connect as the expert, a dataset of its paths, CVAE training. One query of MoveFree-IL-Hybrid: the CVAE samples 16 candidates, the collision check takes the shortest free one; if none is free, a local repair with RRT-Connect on the colliding stretch, and if that fails a full RRT-Connect from start to goal; every path is timed by a spline and TOPP-RA" src="docs/assets/diagram_dark.svg">
</picture>

Each query asks for a collision-free motion of the robot from a start to a goal configuration, around one box that stands in the way. RRT-Connect plans the training data offline. A CVAE learns from it to propose paths for a new scene in one pass.

![One scene in four panels: the task, the single MSE path through the box, the 16 CVAE candidates on both sides of the box, and the shortest free candidate](docs/assets/how_it_works_sides.png)

Why a generative model: in similar scenes the expert passes the box on different sides. A model that regresses one path learns their average, which goes through the box. The CVAE samples paths on each side instead.

| Method | How it plans | Fails when |
| --- | --- | --- |
| RRT-Connect (baseline) | The classical sampling planner. It grows two trees from the start and the goal until they meet, then shortens the path. It is also the expert whose paths the models learn from. | no path is found within 5 s |
| MoveFree-IL (MSE) | A network regresses one path from the scene. Where the expert passes the box on different sides in similar scenes, it learns their average, which often goes through the box. It is the baseline that shows the learning problem. | its one path collides |
| MoveFree-IL (CVAE) | A conditional generative model samples 16 different paths in a single pass, and the shortest collision-free one is used. | none of the 16 is free |
| MoveFree-IL-Hybrid (CVAE) | As MoveFree-IL, but when no candidate is free it repairs the colliding stretches with a local RRT-Connect, and falls back to full RRT-Connect if the repair fails. On the final test it solved all 1,000 queries, as RRT-Connect did, with a median planning time about 16 times lower. | the fallback finds no path within 5 s |

Every method hands its geometric path to the same post-processing: a spline, timed with TOPP-RA within the joint velocity and acceleration limits. Planning time ends at the geometric path.

![The three methods side by side on six scenes, each panel labelled with the method and its planning time](docs/assets/methods.gif)

MoveFree-IL and MoveFree-IL-Hybrid with the CVAE model; when a candidate passes directly, both move exactly alike.

## Results

| Method | Final test | OOD size and yaw | OOD place | Median planning time, final test |
| --- | ---: | ---: | ---: | ---: |
| RRT-Connect (baseline) | 100.0 % | 99.1 % | 100.0 % | 280 ms |
| MoveFree-IL (CVAE) | 86.5 % | 47.4 % | 69.0 % | 15.3 ms |
| MoveFree-IL-Hybrid (CVAE) | 100.0 % | 99.1 % | 100.0 % | 17.4 ms (16× faster) |

Success rates on 1,000 scenes per set. Learned methods: the mean over 3 model seeds. RRT-Connect: 3 planner seeds on the final test, planner seed 0 on the OOD sets. A planning time is the median of each run, averaged over the seeds before rounding; the speed-up is the ratio of these averages. On "OOD size and yaw" no method solved 9 scenes, so 99.1 % is the ceiling for every method.

Timings come from one machine: MacBook Pro (16-inch, 2023), Apple M2 Pro, 12-core CPU (8 performance, 4 efficiency), 16 GB, macOS 26.6.2. Each run is one process, with PyTorch on one thread. The candidates are checked on one core, one after another and shortest first, until one is free; most of the planning time, about 15 ms at the median, goes into proving that candidate free.

<picture>
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/results_planning_time.png">
  <img src="docs/assets/results_planning_time_dark.png" alt="The share of the final-test queries planned within a given time, on a logarithmic axis, one curve per run: MoveFree-IL near 15 ms, MoveFree-IL-Hybrid near 17 ms with a tail to about 1 s, RRT-Connect near 280 ms">
</picture>

The share of the final-test queries whose planning ended within a given time, solved or not, one curve per model seed or planner seed.

All five success criteria (C1–C5) pass with every seed. On queries both methods solved, MoveFree-IL-Hybrid executes within about 5 % of RRT-Connect at the median and reaches the goal sooner end to end on every set; paths it repaired take longer to execute, because they are not pruned ([Future work](docs/SPEC.md#future-work)). More figures in [docs/SPEC.md](docs/SPEC.md#results): success per set and seed with intervals, the steps and stages of planning, the ablations, path quality and training.

## Quickstart

**Install** MoveFree and fetch the UR5e robot model from MuJoCo Menagerie:

```bash
git clone https://github.com/rparak/MoveFree.git && cd MoveFree
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e .
python scripts/fetch_models.py
```

**Download the trained models** (17 MB: the six final training runs, checked against their pinned SHA-256 and unpacked into `runs/`; see the [model card](docs/MODEL_CARD.md)). The robot model comes separately, from the step before.

```bash
python scripts/fetch_models.py --release configs/release/v1.0.0.yaml --assets models
```

**Plan one query** with MoveFree-IL-Hybrid (CVAE):

```python
from movefree.setup import load_setup

setup = load_setup()  # the configs of this repository
scene = setup.random_scene(seed=121006)  # a start, a goal and a box on their direct motion
planner = setup.planner("il_hybrid")  # with the released CVAE
time_limit = setup.time_limit("il_hybrid")
result = planner.plan(scene.q_start, scene.q_goal, scene, time_limit, seed=0)
print(result.status.value, f"{result.planning_time * 1e3:.0f} ms", f"{result.duration:.2f} s")
```

It prints the status, the planning time and the duration of the timed trajectory, for example `success 21 ms 1.45 s`. [examples/plan_scene.py](examples/plan_scene.py) goes on from here: each method, a scene of your own, and the motion replayed in the MuJoCo viewer.

MoveFree needs Python 3.11 or newer on macOS (Apple Silicon) or Linux; Windows is untested. `toppra` 0.6.3 is built from source and needs a C compiler (on macOS: `xcode-select --install`). The viewer runs under `mjpython` on macOS. More in [CONTRIBUTING.md](CONTRIBUTING.md).

## Guides

| Task | Start here |
| --- | --- |
| Use the library: plan with each method, replay a result | [examples/plan_scene.py](examples/plan_scene.py) |
| Run the benchmark on a scene set | [docs/BENCHMARK.md](docs/BENCHMARK.md) |
| Generate a dataset and train your own model | [docs/TRAINING.md](docs/TRAINING.md) |
| Reproduce the published results | [docs/REPRODUCE.md](docs/REPRODUCE.md) |

For depth: the specification with the methods, the evaluation protocol and every result ([docs/SPEC.md](docs/SPEC.md)), the key decisions ([docs/decisions/](docs/decisions/README.md)), the known issues ([docs/KNOWN_ISSUES.md](docs/KNOWN_ISSUES.md)) and the model card ([docs/MODEL_CARD.md](docs/MODEL_CARD.md)).

## Limitations

- The results hold for scenes of this type: a UR5e in simulation, one box on the direct path, and a known scene; there is no perception.
- MoveFree-IL drops out of distribution, to 47 % and 69 %; MoveFree-IL-Hybrid recovers by repair and fallback, and on "OOD size and yaw" its 95th percentile of planning time comes close to that of RRT-Connect.
- Repaired paths are not pruned and take longer to execute.
- The safety margin of 0.01 m holds at the checked samples; between two samples a path can come closer, by at most about 0.1 mm as measured.
- All timings come from one machine, an Apple M2 Pro with the models on the CPU.

More in [docs/KNOWN_ISSUES.md](docs/KNOWN_ISSUES.md).

## Author

**Roman Parak, Ph.D.** · [roman.parak@outlook.com](mailto:roman.parak@outlook.com) · [GitHub](https://github.com/rparak)

## Citation

If you use MoveFree in your work, please cite it:

```bibtex
@software{parak_movefree_2026,
  author  = {Parak, Roman},
  title   = {MoveFree: imitation learning for collision-free motion planning in MuJoCo},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/rparak/MoveFree}
}
```

The citation metadata is in [CITATION.cff](CITATION.cff).

## License

MoveFree is licensed under the [Apache License 2.0](LICENSE). The UR5e model, which `scripts/fetch_models.py` downloads from MuJoCo Menagerie, keeps its BSD 3-Clause licence; see [NOTICE](NOTICE) and `third_party/`.
