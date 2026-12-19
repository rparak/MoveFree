# Reproduce the published results

Every published number comes from a stored run, and the final report names them all. There are two routes: rebuild the report from the released runs, which takes seconds after the download, or make every run again from scratch. The times are those of the machine of the published results, an Apple M2 Pro. The rebuild of the report was timed, the other times are rough: they come from stored runs.

## Route A: rebuild the report from the released runs

```bash
python scripts/fetch_models.py
python scripts/fetch_models.py --release configs/release/v1.0.0.yaml --assets models runs paths report
python scripts/report_final.py --config configs/report/final.yaml --name final_report_check
new=$(ls -d runs/*_final_report_check | tail -1)
cmp $new/report.md runs/2026-12-11_1224_final_report/report.md
cmp $new/metrics.json runs/2026-12-11_1224_final_report/metrics.json
```

The four archives of the release, about 410 MB together, are checked against the SHA-256 in `configs/release/v1.0.0.yaml` and unpacked into `runs/`: the six final models, every evaluation and analysis run that the report reads, their stored paths, and the report itself with its figures. `report_final.py` checks every run against the role it plays and gives the verdicts on C1 to C5; both `cmp` commands print nothing when the rebuilt report is identical. This needs no planning. The rebuild took 6 s, timed once with `/usr/bin/time` at a 1-minute load below 1.5, without the download and the unpacking.

## Check that the runs repeat

Criterion C5 asks that a run made again gives the same verdicts and the same paths. On a quiet machine, run the three methods on the first 50 scenes of the final test and compare them with the stored runs:

```bash
python scripts/evaluate.py --config configs/evaluation/final_reproduction.yaml --setting rrt_connect_p0 --max-load 1.5 --name c5b_rrt_connect
python scripts/evaluate.py --config configs/evaluation/final_reproduction.yaml --setting il_n16 --model s0 --max-load 1.5 --name c5b_il
python scripts/evaluate.py --config configs/evaluation/final_reproduction.yaml --setting il_hybrid_n16_b0p05 --model s0 --max-load 1.5 --name c5b_il_hybrid
python scripts/compare_runs.py --name c5b_check \
  --pair runs/2026-12-11_0039_final_reproduction_rrt_connect_p0 runs/<the c5b_rrt_connect run> \
  --pair runs/2026-12-11_0041_final_reproduction_il_n16_s0 runs/<the c5b_il run> \
  --pair runs/2026-12-11_0043_final_reproduction_il_hybrid_n16_b0p05_s0 runs/<the c5b_il_hybrid run>
```

It takes about 10 minutes. The verdicts must be the same and the paths identical bit for bit; a query whose search the time limit cut in either run is exempt from the path check, and the check lists it. Planning times differ from machine to machine and are not compared.

## Route B: from scratch

The same scripts made every published run, one at a time, from a clean work tree. The times below are rough: they come from the timestamps of the stored runs on an Apple M2 Pro, and include pauses of 75 s between timed runs.

| Step | Command | Time, rough |
| --- | --- | --- |
| 1. The dataset | `python scripts/generate_dataset.py --config configs/datasets/final.yaml --name final --workers 12` | 5.5 h |
| 2. Twelve models: the CVAE and the MSE baseline with seeds 0, 1 and 2, and the CVAE on 5,000 and 10,000 training scenes | `python scripts/train.py --config configs/training/final/<model>.yaml --name final_<model> --dataset <dataset>`, once per file in `configs/training/final/` | 2 h for the target check of the full training set, less for the smaller sets, then 20–35 min a model; about 9 h |
| 3. The final test, its timing repeat and the OOD sets | `python scripts/evaluate.py --config configs/evaluation/<set>.yaml --setting <setting> [--model <model>] --max-load 1.5 --name <name>`, for every run that `configs/report/final.yaml` names | 4 h |
| 4. The ablations: N, the MSE planner, the dataset size | the same, with the settings `il_n8` to `il_hybrid_n64_b0p05`, `il_n1` with `mse_s*`, and `il_n16` and `il_hybrid_n16_b0p05` with `scenes5000_s*` and `scenes10000_s*` | 2.5 h |
| 5. The model alone (C4) and the class coverage | `python scripts/evaluate_model.py --run runs/<model run> --dataset <dataset> --split test --samples 8 --name c4_<model>`, and `--samples 16` for the coverage | 35 min |
| 6. The inference time | `python scripts/measure_inference.py --config configs/evaluation/final_test.yaml --setting il_n16 --model <model> --max-load 1.5 --name inference_<model>` | 10 min |
| 7. The report | `python scripts/report_final.py --config <your report config> --name final_report` | 6 s, timed as in route A |

`configs/report/final.yaml` lists the run of every role. Your runs get other folder names: name them in a copy of that config. For the models of steps 3 to 6, see [Benchmark your own model](BENCHMARK.md#benchmark-your-own-model).

The training configs in `configs/training/final/` are those that made the published models, resolved from their runs. Trained again from the stored dataset, the CVAE of seed 0 gave the same model, byte for byte apart from the commit it records.

Planning times depend on the machine. The verdicts and the paths were checked to repeat on the machine that made them (C5).
