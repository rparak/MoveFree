# 0007. MoveFree-IL-Hybrid: check, local repair, fallback

Status: Accepted

## Context

MoveFree-IL fails whenever all its candidates collide, more often out of distribution. Often only a short stretch of a candidate collides. A planner that matches RRT-Connect in success should repair that stretch and keep the speed of the learned path in most queries.

## Decision

1. **Check.** The CVAE gives N candidates, checked shortest first. The first collision-free one is the path.
2. **Local repair** of the shortest candidate. Its free waypoints are anchors. Where the segment between two neighbouring anchors collides, RRT-Connect searches a way between them. The way is pruned, not shortcut. All stretches share one repair budget per query.
3. **Fallback.** If the start or goal of the candidate is not free, a search fails or the budget runs out, the full RRT-Connect planner runs within what is left of the 5 s.
4. Repair and fallback use the RRT-Connect settings of the baseline and the margin of 0.01 m.
5. **N = 16 and a repair budget of 0.05 s,** chosen on 700 validation scenes, never on a test set, by a rule fixed before the runs:
   - (a) MoveFree-IL reaches a lower 95 % Wilson bound of at least 80 %.
   - (b) MoveFree-IL-Hybrid reaches at least 99 % of the RRT-Connect success rate.
   - (c) The lowest median planning time wins. Settings within the spread of the model seeds are tied, and a tie goes to the smaller N, then the smaller budget.

   The grid was N ∈ {8, 16, 32, 64} × {0.05, 0.1, 0.2, 0.5} s. (a) and (b) had to hold for all three model seeds.

## Consequences

- N = 8 failed (a) on two seeds. With N = 16 the budgets 0.05 s and 0.1 s were tied, so 0.05 s won. It sends 3.1–4.0 % of the validation queries to the fallback, against 0.6 %.
- Every query reports its last stage and the repaired share of its path.
- A repaired path is not pruned as a whole, so it takes longer to execute.

Sources: the decision log entries of 2026-11-27, 2026-12-05, 2026-12-07 (full rationale: [docs/DECISIONS.md at 17a6776](https://github.com/rparak/MoveFree/blob/17a6776d1cc3cfd6769fb1f1ebde9bb220b18dbd/docs/DECISIONS.md)).
