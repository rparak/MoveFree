# Architecture Decision Records

Key design decisions of MoveFree, one file each. The full log with its rationale is [docs/DECISIONS.md at 17a6776](https://github.com/rparak/MoveFree/blob/17a6776d1cc3cfd6769fb1f1ebde9bb220b18dbd/docs/DECISIONS.md). The specification is [SPEC.md](../SPEC.md).

| No. | Title | Summary |
| --- | --- | --- |
| 0001 | [Imitation learning with a CVAE](0001-imitation-learning-with-a-cvae.md) | A CVAE predicts the 14 inner waypoints of a 16-waypoint path in one pass, with MSE regression as the baseline. |
| 0002 | [The compared methods and their names](0002-compared-methods.md) | RRT-Connect (baseline), MoveFree-IL (MSE), MoveFree-IL (CVAE) and MoveFree-IL-Hybrid (CVAE), and nothing else. |
| 0003 | [Scenes: one box on the direct motion](0003-scene-generation.md) | Query first, one box at 0.2–0.8 of the direct motion, two OOD sets, unsolved scenes count as failures. |
| 0004 | [One shared collision checker](0004-one-shared-collision-checker.md) | Exact distances, 0.01 m to evaluate and 0.02 m for the expert, capsules and boxes with a capsule-through-box test. |
| 0005 | [The expert pipeline and a fair comparison](0005-expert-pipeline-and-fair-comparison.md) | Shortcut and prune with 50 iterations, one spline and TOPP-RA for all, 5 s, planning time ends at the geometric path. |
| 0006 | [Homotopy classes and the scene encoding](0006-homotopy-classes-and-scene-encoding.md) | Left, right, over or under from the TCP path seen from above, and 3 obstacle slots with a mask. |
| 0007 | [MoveFree-IL-Hybrid: check, local repair, fallback](0007-il-hybrid-repair-and-fallback.md) | Shortest free candidate, else a pruned local repair, else full RRT-Connect, with N = 16 and 0.05 s chosen by a stated rule. |
| 0008 | [Reproducibility](0008-reproducibility.md) | Required seeds, datasets with every path, splits by scene seed, untouched final sets, runs from a clean tree. |
| 0009 | [How results are judged](0009-how-results-are-judged.md) | The benchmark judges every result itself, and C1 to C5 pass only by fixed rules on named runs. |
| 0010 | [Pinned versions and robot limits](0010-pinned-versions-and-robot-limits.md) | MuJoCo 4.0.1, toppra 0.6.3, torch 2.15.0, a pinned UR5e model, 5.0 rad/s² and the elbow at ±180°. |

## Writing a new ADR

A decision that a reader of the code or of the results needs gets an ADR, added in the pull request that makes it, with a row in the table above. Process decisions, such as how branches or reviews work, go into [CONTRIBUTING.md](../../CONTRIBUTING.md) instead. The file is `NNNN-<title>.md` with the next number, about half a page:

```markdown
# NNNN. <Title>

Status: Accepted | Superseded by NNNN
Date: YYYY-MM-DD

## Context

Why a decision was needed.

## Considered options

Optional, for a choice between alternatives: each option with its main advantage and drawback, and the numbers that compared them, with the runs they come from.

## Decision

What was decided, with its numbers.

## Consequences

What follows from it, what it rules out and what it costs.
```

An ADR is not edited once it is accepted: a later decision that replaces it is a new ADR, and the old one gets the status "Superseded by NNNN". The ADRs 0001 to 0010 were written at the release of v1.0 and keep their form.
