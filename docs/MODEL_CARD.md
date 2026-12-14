# Model card: the MoveFree CVAE, v1.0.0

The released model proposes collision-free paths for a UR5e robot arm around one box, for MoveFree-IL (CVAE) and MoveFree-IL-Hybrid (CVAE). The release also holds the MSE baseline, MoveFree-IL (MSE), for comparison.

## The model

- **Type:** a conditional variational autoencoder (CVAE) with a latent space of 4 dimensions. The decoder has three hidden layers of 512 units; the encoder, used in training only, has two.
- **Input:** the scene: the start and goal configurations of the robot and the box (up to 3 obstacle slots with a mask, sorted by distance from the base), 39 numbers.
- **Output:** one path per latent sample, 16 waypoints in joint space [rad]. A planner draws 16 samples in one pass and uses the shortest collision-free one.
- **The MSE baseline:** the same decoder trained to regress one path, without a latent space.
- **Size:** about 3.7 MB per CVAE checkpoint, 2.4 MB for the MSE baseline. 16 candidates take about 0.19 ms per call on the CPU of an Apple M2 Pro.

## Training data

- **Expert:** RRT-Connect with shortcut and prune, planning with a safety margin of 0.02 m, twice the 0.01 m that the evaluation checks.
- **Scenes:** 20,000 random scenes of the training distribution (scene seeds 100000–119999): a random start and goal of the UR5e and one box placed on their direct motion.
- **Paths:** the expert planned each scene with 20 planner seeds, and every path it found is kept, so a scene can show several ways around the box.
- **Selection:** by validation success ([how the model is chosen](TRAINING.md#how-the-model-is-chosen)). The three CVAE models were selected at epochs 48, 36 and 63 of 75.
- **Settings:** `configs/training/final/` holds the resolved config of each released model; [docs/TRAINING.md](TRAINING.md) says how to train one.

## Intended use

- Planning in MuJoCo simulation for a UR5e with one box between the start and the goal, through `movefree.setup.load_setup()` or the planners of `movefree.hybrid`.
- Benchmarks and research on learned motion planning.

It is not meant for a real robot without its own validation, for other robots, or for scenes with other obstacles than one box.

## Evaluation

Success rates on 1,000 scenes per set, which no model or setting saw before: the mean over the three models (seeds 0, 1 and 2), with the lowest and the highest seed in brackets.

| | Final test | OOD size and yaw | OOD place |
| --- | ---: | ---: | ---: |
| MoveFree-IL (CVAE), 16 candidates | 86.5 % (85.3–87.1) | 47.4 % (43.1–53.8) | 69.0 % (64.5–72.0) |
| MoveFree-IL-Hybrid (CVAE) | 100.0 % | 99.1 % | 100.0 % |
| MoveFree-IL (MSE), 1 candidate | 16.0 % (15.2–17.6) | | |

On "OOD size and yaw" no method solved 9 scenes, so 99.1 % is the ceiling. MoveFree-IL-Hybrid (CVAE) plans at a median of 17.4 ms on the final test (17.1–17.7 ms per seed), 16 times faster than RRT-Connect at 280 ms. Every number, interval and run is in [docs/SPEC.md](SPEC.md).

## Limitations

- **Out of distribution** the model alone drops: with larger, more turned boxes it solves about half of the scenes, and MoveFree-IL-Hybrid (CVAE) relies on repair and fallback.
- **The homotopy class "under" the box** is rare in the data and rarely sampled: with 16 samples the CVAE covers it in about 19 % of the test scenes where the expert found it, against 62–64 % for the other classes.
- **The safety margin** of 0.01 m is checked at samples along the path; between two samples a path can come closer, by at most about 0.1 mm as measured.
- **Paths are not pruned as a whole:** the 16 waypoints are a fixed output format, and a repaired path keeps the kinks of its repair.

## Files and license

The models come as the release asset `movefree-v1.0.0-models.zip` (SHA-256 `2621d8a04ef48a42e6205021d412fc02951931dd847910b7399a03831fc8235b`), fetched with:

```bash
python scripts/fetch_models.py --release configs/release/v1.0.0.yaml --assets models
```

It unpacks six training runs into `runs/`: the CVAE and the MSE baseline with seeds 0, 1 and 2. Each run holds the selected model (`checkpoint.pt`), its resolved config, the history of its training and the commit it was made with; the model after the last epoch is left out. The models are licensed under the [Apache License 2.0](../LICENSE), like the code.
