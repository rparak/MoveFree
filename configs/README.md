# Configs

Every parameter of MoveFree lives in a YAML file here. Each file is loaded into a typed
dataclass of `movefree.config`, named in its header comment, which rejects unknown or missing keys.
Paths inside a config are relative to `configs/` unless its header says otherwise.

Status:

- **final**: made, or is read by, a published result, or is the config of a user task.
- **development record**: kept for now, but its values are not those of the published
  results.

Configs of development runs are not kept here. Every stored run holds its resolved
`config.yaml`, and its `git_commit.txt` names the commit with the original files.

| Config | Status | What it holds | Used by |
|---|---|---|---|
| `robots/ur5e.yaml` | final | the UR5e: model, joint limits, collision capsules | every script |
| `collision/checker.yaml` | final | the shared collision checker: 0.01 m margin, segment resolution | every script |
| `scenes/train.yaml` | final | in-distribution scenes: start, goal and one box on their direct motion | the dataset, the final test |
| `scenes/ood.yaml` | final | the OOD set "OOD size and yaw": larger, turned boxes | `evaluation/ood_size_yaw_final.yaml` |
| `scenes/ood_place.yaml` | final | the OOD set "OOD place": the box nearer the start or the goal | `evaluation/ood_place_final.yaml` |
| `planners/rrt_connect.yaml` | final | RRT-Connect: the expert and the baseline, 5 s limit | `generate_dataset.py`, `evaluate.py`, `replay.py` |
| `planners/il.yaml` | final | MoveFree-IL: N = 16 candidates, the model | `evaluate.py` |
| `planners/il_hybrid.yaml` | final | MoveFree-IL-Hybrid: candidates, repair, fallback | `evaluate.py` |
| `planners/postprocessing.yaml` | final | spline and TOPP-RA timing, the same for every method | every planning script |
| `datasets/final.yaml` | final | the dataset of the published models: 20,000 training scenes, validation, final test | `generate_dataset.py` |
| `training/final/*.yaml` | final | the 12 published training runs: CVAE and MSE, seeds 0–2, and the dataset-size ablation | `train.py` |
| `training/cvae.yaml`, `training/mse.yaml` | final | the CVAE and the MSE model, every key commented: the published models of seed 0, the starting point for a model of your own | `train.py` |
| `evaluation/final_test.yaml` | final | the benchmark on the 1,000 scenes of the final test | `evaluate.py` |
| `evaluation/ood_size_yaw_final.yaml` | final | the benchmark on "OOD size and yaw" | `evaluate.py` |
| `evaluation/ood_place_final.yaml` | final | the benchmark on "OOD place" | `evaluate.py` |
| `evaluation/final_reproduction.yaml` | final | the reproduction check: 50 scenes, every method twice | `evaluate.py` |
| `analysis/model.yaml` | final | how the paths of a trained model are reported on a dataset split | `evaluate_model.py` |
| `analysis/inference.yaml` | final | the timing of model inference on the CPU and the GPU | `measure_inference.py` |
| `analysis/path_quality.yaml` | final | the path quality of the methods from the stored paths of the final runs | `analyze_path_quality.py` |
| `report/final.yaml` | final | the runs of the final report, by role | `report_final.py` |
| `release/v1.0.0.yaml` | final | the archives of the release v1.0.0: the models, the runs of the report, the stored paths, the report and its figures, each with its SHA-256 | `package_release.py`, `fetch_models.py` |
| `examples/dataset.yaml` | final | the expert of the published dataset on a few scenes, from scene seed 900000 | `examples/make_dataset.py` |
| `examples/cvae.yaml`, `examples/mse.yaml` | final | a small CVAE and a small MSE model: the steps of the published models in seconds | `examples/train_model.py` |
| `examples/benchmark.yaml` | final | the three methods on the first 20 scenes of the final test, with the released model | `examples/benchmark.py` |
| `viz/render.yaml` | final | the look of rendered scenes and motions | `replay.py` |
| `viz/results.yaml` | final | the result figures | `plot_results.py` |
| `viz/readme_assets.yaml` | final | the runs that the README figures and animation are made from | `make_readme_assets.py` |
| `viz/hero.yaml` | final | the hero animation: the nine scenes and their rule, the views a camera is chosen from, look and timing | `render_hero.py` |
| `viz/methods_animation.yaml` | final | the animation of the three methods: the runs, the rule of the example scenes, the fixed view of every clip, look, timing and the still image | `render_methods.py` |
| `viz/how_it_works.yaml` | final | the four-panel images of "How it works": scene rules, cameras and look | `render_how_it_works.py` |
| `viz/diagram.yaml` | final | the diagram of "How it works": layout, labels and the colours of both styles | `make_readme_assets.py` |

## Scene seeds

Every scene is a pure function of its seed, so the seed ranges keep the sets apart:

| Seeds | Set |
|---|---|
| 100000–119999 | training scenes of the published dataset |
| 120000–120999 | validation scenes of the published dataset |
| 121000–121999 | the final test (the first 20: `examples/benchmark.yaml`; the first 50: the reproduction check) |
| 130000–130999 | OOD size and yaw |
| 140000–140999 | OOD place |
| 900000 and up | the scenes of `examples/make_dataset.py` (`--seed`, default 900000): training scenes, then the validation scenes |

Choose a seed of 900000 or more for scenes of your own, so they never overlap a published set.
A unit test checks that the example's seeds lie above every published range.

The tests check the final configs against the published runs: `tests/unit/config/` loads every
config, and `tests/integration/test_final_training_configs.py` compares `training/final/*.yaml`
with the stored training runs.
