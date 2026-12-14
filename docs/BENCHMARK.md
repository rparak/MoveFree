# Run the benchmark

The benchmark plans one query per scene of a scene set with one method, judges every result, and stores everything in a run folder. Every number of the published results comes from such runs. Times are rough: they come from stored runs on the machine of the published results, an Apple M2 Pro.

## What is measured

- **A success** is a geometric path from the start to the goal that the benchmark's own collision checker accepts, with the safety margin of 0.01 m, found within the time limit of 5 s. The timed trajectory is checked as well, against the joint limits and for collisions along its spline, and reported separately.
- **The planning time** runs from the call of `plan` to the geometric path. The spline and TOPP-RA come after it and are the same for every method; they are timed separately.
- **The first 5 queries** of a run are planned and counted, but left out of the timing statistics, so that the warm-up of a process does not count.
- **Every query has a seed.** The same scene, method, model and seed give the same path.

## Start with the example

```bash
python examples/benchmark.py
```

It runs RRT-Connect (baseline), MoveFree-IL (CVAE) and MoveFree-IL-Hybrid (CVAE) with the released model on the first 20 scenes of the final test, in about half a minute, and prints one table. Each method is a run of its own under `runs/`.

To compare your own model with the released one, give `--training-run` once per model:

```bash
python examples/benchmark.py --training-run runs/<your run> --training-run runs/2026-12-06_1632_final_cvae_s0_base_s0
```

## A full scene set

`scripts/evaluate.py` runs one setting of an evaluation config on all its scenes. The configs of the published sets are in `configs/evaluation/`:

| Config | Scenes | Seeds |
| --- | --- | --- |
| `final_test.yaml` | the final test, from the training distribution | 121000–121999 |
| `ood_size_yaw_final.yaml` | larger boxes, turned further | 130000–130999 |
| `ood_place_final.yaml` | the box nearer to the start or the goal | 140000–140999 |

A setting names the method and its options, for example `rrt_connect_p0` (planner seed 0), `il_n16` (16 candidates) or `il_hybrid_n16_b0p05` (16 candidates and a repair budget of 0.05 s). A learned setting also needs a model of the config, such as `s0`:

```bash
python scripts/evaluate.py --config configs/evaluation/final_test.yaml \
  --setting il_hybrid_n16_b0p05 --model s0 --name final_test_il_hybrid_s0
python scripts/evaluate.py --config configs/evaluation/final_test.yaml \
  --setting rrt_connect_p0 --name final_test_rrt_connect_p0
```

A learned method takes about 5 minutes for 1,000 scenes, RRT-Connect about 10.

### Benchmark your own model

Add its training run to the `models` of a copy of the evaluation config, and name it with `--model`.

## Keep the timings clean

Planning times depend on the machine and on what else runs on it. Close other programs, run one benchmark at a time, and give a load limit:

```bash
python scripts/evaluate.py --config configs/evaluation/final_test.yaml \
  --setting rrt_connect_p0 --max-load 1.5 --name final_test_rrt_connect_p0
```

Above that 1-minute load average the run writes nothing and exits with code 3, so that it can be started again later. Every run stores the load at its start and its end.

## What a run stores

| File | Content |
| --- | --- |
| `config.yaml` | every config the run used, resolved, with the setting and the model |
| `git_commit.txt` | the commit of the code, and whether the work tree differed from it |
| `environment.json` | the operating system, the CPU and its memory, Python and the library versions |
| `queries.jsonl` | one line per query: its seeds, its outcome, its times and the stage of MoveFree-IL-Hybrid (CVAE) |
| `paths.npz` | the geometric path and the timed trajectory of every solved query |
| `metrics.json` | the counts of the outcomes, the planning times with the times by step and of the post-processing, the path and trajectory measures, the load of the machine |

A run is never overwritten: each one gets a folder of its own, named by its start time and `--name`.

## Compare two runs

`scripts/compare_runs.py` checks that a repeated run gives the same verdicts and the same paths, bit for bit, as a stored one:

```bash
python scripts/compare_runs.py --name check_repeat --pair runs/<stored run> runs/<repeat>
```

A query whose planning hit the time limit in either run is exempt from the path check, because where a search stops then depends on the clock; the check lists those queries.

## Look at a result

`scripts/replay.py` shows the stored paths and trajectories of a run without planning again: as images, as the frames of a motion, or in the MuJoCo viewer (`--mode window`, under `mjpython` on macOS):

```bash
python scripts/replay.py --mode image --evaluation-run runs/<run> --scene-seeds 121006 --name look_121006
```

To plan a scene and watch it at once, use [examples/plan_scene.py](../examples/plan_scene.py) `--replay`.
