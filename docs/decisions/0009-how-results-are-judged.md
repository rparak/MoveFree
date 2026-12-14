# 0009. How results are judged

Status: Accepted

## Context

Figures that a planner reports about itself are not comparable between methods. A judge that repeats a planner's own check at the same samples cannot disagree with it. The models and RRT-Connect are both random, so a criterion needs a rule for seeds.

## Decision

- **One judge.** The benchmark builds its own checker. A query succeeds if its path starts at the start, reaches the goal, keeps 0.01 m at every waypoint and along every segment, and arrives within 5 s. Model validation uses the same judge.
- **Trajectories** are checked for collisions at the samples of their spline (at most 0.5° per joint apart), and against the limits in time.
- **Seeds.** A criterion passes only if it passes for each of the three model seeds. C1 and C2 compare each model seed with the mean of RRT-Connect over planner seeds 0, 1 and 2.
- **C1:** MoveFree-IL-Hybrid succeeds at least 99 % as often as RRT-Connect.
- **C2:** its median planning time is at least 5× lower, in two separate timed runs.
- **C3** is measured on the method: MoveFree-IL with N = 16 candidates succeeds in at least 80 % of queries.
- **C4** compares the models at n = 1, by the per-sample success rate and the class coverage. The worst CVAE seed must strictly beat the best MSE seed in both.
- **C5:** (a) every number traces to a run from a clean tree with its commit, config, seed and dataset hash. (b) Each method, run twice on 50 test scenes from one commit, gives the same verdicts. Paths and trajectories are bitwise identical for every query without a clock cut in either run. A clock cut means a time budget ran out or the planning time reached the limit.
- **Named runs.** The verdicts come only from runs that `configs/report/final.yaml` names by role. A criterion with missing runs does not pass.

## Consequences

- No method passes on its own report.
- Clock-cut queries are listed, not hidden.
- The three-seed rule does not apply to C5.

Sources: the decision log entries of 2026-12-01, 2026-12-02, 2026-12-05, 2026-12-07, 2026-12-08 (full rationale: [docs/DECISIONS.md at 17a6776](https://github.com/rparak/MoveFree/blob/17a6776d1cc3cfd6769fb1f1ebde9bb220b18dbd/docs/DECISIONS.md)).
