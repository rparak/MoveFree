# 0004. One shared collision checker

Status: Accepted

## Context

The success rate of every method depends on what counts as a collision. With different checks, a comparison would measure the checkers. MuJoCo contacts are boolean and carry no margin. And MuJoCo 4.0.1 reports a positive distance for a capsule skewered through a wide, thin box, which is a robot link through an obstacle plate.

## Decision

- **One checker** serves the expert, the spline recheck, MoveFree-IL, the repair and fallback of MoveFree-IL-Hybrid, the check of training targets and the benchmark's judge.
- **Its own `MjData`,** never the data of a running simulation.
- **Exact distances.** `mj_geomDistance` measures signed distances between explicit pairs: robot and box, robot and floor (except the mount bodies), robot and itself (except parent and child bodies).
- **Two margins.** A configuration is free if every pair keeps the safety margin. Evaluation, the baseline, and the repair and fallback use 0.01 m. The expert plans dataset paths at 0.02 m, so a model that copies a path with a small error still passes.
- **Segments** are checked at most 0.5° per joint apart. A wrist point moves up to about 2 cm between samples, and 0.01 m covers the dip that allows.
- **Capsules and boxes only.** The UR5e flange cylinder is checked as the capsule that contains it. Other shapes are refused.
- **Its own capsule-through-box test.** If the axis of a capsule passes through a box, the pair counts as a penetration of at least the capsule radius.

## Consequences

- A new shape needs a comparison against independent geometry first.
- The workaround is tied to MuJoCo 4.0.1, whose behaviour a test pins ([0010](0010-pinned-versions-and-robot-limits.md)).
- The margin holds at the checked samples. Between them, dips of up to about 0.1 mm below it were measured.

Sources: the decision log entries of 2026-11-29, 2026-11-30, 2026-12-01, 2026-12-07 (full rationale: [docs/DECISIONS.md at 17a6776](https://github.com/rparak/MoveFree/blob/17a6776d1cc3cfd6769fb1f1ebde9bb220b18dbd/docs/DECISIONS.md)).
