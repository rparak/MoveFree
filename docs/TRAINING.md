# Generate a dataset and train a model

A model learns from the paths of the expert, RRT-Connect, on random scenes. The loop has three steps: make a dataset, train a model, benchmark it. The examples run the loop small, in under a minute. The scripts run it at full size. Times are rough: they come from stored runs on the machine of the published results, an Apple M2 Pro.

## The loop, small

```bash
python examples/make_dataset.py              # 24 scenes of expert paths, under data/
python examples/train_model.py               # a small CVAE on that dataset, under runs/
python examples/benchmark.py --training-run runs/<your run> --training-run runs/2026-12-06_1632_final_cvae_s0_base_s0
```

`train_model.py` prints the last command with its own run filled in, and the command that plans one scene with it:

```bash
python examples/plan_scene.py --training-run runs/<your run>
```

`--model mse` trains the MSE baseline instead of the CVAE. The example scenes start at seed 900000, apart from every published scene set, and a small model on 24 scenes solves few of them by itself: MoveFree-IL-Hybrid (CVAE) then reaches its goal by repair or fallback.

## A dataset at full size

```bash
python scripts/generate_dataset.py --config configs/datasets/final.yaml --name final --workers 12
```

The published dataset holds 20,000 training scenes, with 20 planner seeds each and every path the expert found, plus the validation and test scenes of the split. It took about 5.5 hours with 12 processes on an Apple M2 Pro. A dataset is written scene by scene; if it stops, continue it with `--resume data/<dataset>`. An existing dataset is never overwritten.

## Training at full size

```bash
python scripts/train.py --config configs/training/cvae.yaml --name cvae_s0 --dataset <dataset>
```

`configs/training/cvae.yaml` holds the settings of the published CVAE; `--dataset` names a folder under `data/` in place of the published dataset. The first run on a dataset checks every training target once, which takes about 2 hours for the published dataset; the training itself takes about 23 minutes on the CPU. `configs/training/mse.yaml` trains the MSE baseline in the same way.

### How the model is chosen

Every 3 epochs the model samples 8 paths for each of 300 validation scenes, and each path is judged by the collision checker. The stored model is the one with the highest share of scenes in which at least one of the 8 paths is free, counted from the end of the KL warm-up.

<picture>
  <source media="(prefers-color-scheme: light)" srcset="assets/training_history.png">
  <img src="assets/training_history_dark.png" alt="Training of the CVAE and the MSE baseline: the training and validation loss per epoch on the left, the validation success on the right, and the selected epoch of each model marked by a circle">
</picture>

The training loss flattens while the validation success varies from one pass to the next, so the model is selected by validation success (the circles), not by loss. The loss of the CVAE (reconstruction and KL) and that of the MSE baseline are different quantities and cannot be compared.

The run folder holds the selected model (`checkpoint.pt`), the model after the last epoch (`checkpoint_last.pt`), the history of every epoch and the resolved config.

## Use your model

Every planner of a learned method takes a training run:

- `examples/plan_scene.py --training-run runs/<run>` plans one scene with it.
- `examples/benchmark.py --training-run runs/<run>` benchmarks it on 20 scenes, next to the released model if you give that too.
- In your own code: `load_setup().planner("il_hybrid", training_run="runs/<run>")`.
- For a full scene set, see [Benchmark your own model](BENCHMARK.md#benchmark-your-own-model).

## Judge the model alone

The benchmark judges a whole method, with its check, repair and fallback. `scripts/evaluate_model.py` judges the model alone: the share of its samples that are collision-free paths (per-sample success), and the share of the homotopy classes found by the expert that its samples cover (class coverage), on one split of a dataset:

```bash
python scripts/evaluate_model.py --run runs/<run> --dataset <dataset> --split test --samples 8 --name model_<run>
```

`<dataset>` is the name of the dataset's folder under `data/`. The published dataset has the splits `train`, `validation` and `test`. A dataset of `examples/make_dataset.py` has `train` and `validation` only, so use `--split validation` for it.

The published comparison of the CVAE with the MSE baseline (criterion C4) is made this way; see [docs/SPEC.md](SPEC.md).
