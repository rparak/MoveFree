# 0002. The compared methods and their names

Status: Accepted

## Context

A learned planner has to be judged against a classical planner on the same scenes. A learned path that is only checked measures the model. A practical planner also has to recover when the model fails. And the learning problem needs a baseline of its own, to show what a generative model adds over regression.

## Decision

Exactly four methods are reported, under these display names:

| Display name | Method key | What it does |
| --- | --- | --- |
| RRT-Connect (baseline) | `rrt_connect` | The classical planner, also the expert of the datasets. The reference of C1 and C2. |
| MoveFree-IL (CVAE) | `il` | Samples N = 16 CVAE candidates and returns the shortest collision-free one. A query in which every candidate collides fails. |
| MoveFree-IL-Hybrid (CVAE) | `il_hybrid` | The same candidates, then a local repair, then a full RRT-Connect fallback ([0007](0007-il-hybrid-repair-and-fallback.md)). |
| MoveFree-IL (MSE) | `il` with an MSE model | The regression baseline as a planner, with its one candidate (N = 1). The baseline of the learning problem (C4), not a competitor. |

`movefree.config.display_name(method, model_kind)` makes the names from the method key and the kind of the model. The keys in code, configs and stored runs stay `rrt_connect`, `il` and `il_hybrid`.

No other method is compared. Other learned planners and a second classical baseline are not part of this release.

## Consequences

- MoveFree-IL costs nothing extra: it is the check stage of MoveFree-IL-Hybrid without the repair.
- All methods run on the same scenes, with the same time limit and the same post-processing ([0005](0005-expert-pipeline-and-fair-comparison.md)).
- The MSE baseline has no hybrid variant.
- The final report, its tables, the figures and the README use the display names. Stored runs keep their keys, so the scripts still read them.

Sources: the decision log entries of 2026-11-27, 2026-12-08, 2026-12-11 (full rationale: [docs/DECISIONS.md at 17a6776](https://github.com/rparak/MoveFree/blob/17a6776d1cc3cfd6769fb1f1ebde9bb220b18dbd/docs/DECISIONS.md)).
