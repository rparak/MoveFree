# 0008. Reproducibility

Status: Accepted

## Context

C5 asks that every reported number can be made again from a stored config, seed and dataset version. Random numbers enter the scenes, the search, the shortcut, the training, the latent draws and the repair. And every timed result depends on the machine.

## Decision

- **Explicit seeds.** A query is `plan(q_start, q_goal, scene, time_budget, *, seed)`, with no default seed. Each source of randomness draws from its own named stream, derived from the seed of the query or of the training run.
- **Datasets store every path,** with its homotopy label, scene seed and planner seed. A manifest holds the content hash, the config and the git commit. Searches end at an iteration limit, not a clock.
- **Targets are made at load time.** The training config chooses K and which paths are used.
- **Splits by scene seed,** in disjoint ranges: training 100,000–119,999, validation 120,000–120,999, test 121,000–121,999, "OOD size and yaw" 130,000–130,999, "OOD place" 140,000–140,999.
- **Untouched final sets.** No model was selected, tuned or analyzed on the test set or the OOD sets before the final evaluation.
- **Runs from a clean tree.** A run stores its resolved config, git commit and environment, and evaluation runs store every path and timed trajectory. Nothing is overwritten.
- **Release assets.** The numbers of the final report are reproducible from the repository and the release assets: the six final models (CVAE and MSE, seeds 0–2) and the runs, each checked against its sha256.
- **Media.** The figures, animations and diagram, and the path-quality tables, were made once from named runs, listed in [SPEC.md](../SPEC.md#media). The media code is kept at the tag `v1.0.0-media`.

## Consequences

- K or the selection of paths can change without planning again.
- A dataset can be regenerated from its config and seeds alone.
- Times cannot be reproduced bit for bit. Queries cut by the clock are exempt from the path check of C5 ([0009](0009-how-results-are-judged.md)).

Sources: the decision log entries of 2026-11-30, 2026-12-01, 2026-12-06, 2026-12-08 (full rationale: [docs/DECISIONS.md at 17a6776](https://github.com/rparak/MoveFree/blob/17a6776d1cc3cfd6769fb1f1ebde9bb220b18dbd/docs/DECISIONS.md)).
