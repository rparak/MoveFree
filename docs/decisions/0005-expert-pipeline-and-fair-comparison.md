# 0005. The expert pipeline and a fair comparison

Status: Accepted

## Context

The methods must be compared on what they plan, not on how their paths are smoothed or timed. The expert of the datasets is the same code as the RRT-Connect baseline. Raw RRT-Connect paths have detours, which make poor demonstrations.

## Decision

- **RRT-Connect** samples uniformly from the joint position limits, tries the goal first, extends a tree by at most 0.2 rad and gives up after 20,000 samples.
- **Shortcut and prune:** prune, 50 random shortcuts, prune. From 50 to 100 shortcuts the median path got only 0.4 % shorter, for 0.11 s more.
- **Datasets** are planned without a time limit, so the iteration limit ends a search at the same point on every machine.
- **One post-processing for every method.** A cubic spline through the waypoints is rechecked at 0.5° per joint and refitted where it fails. TOPP-RA then times it within the velocity and acceleration limits, with a reserve of 2 %.
- **One time limit,** 5 s per query. For MoveFree-IL-Hybrid it covers sampling, check, repair and fallback. A valid path after the limit is a failure.
- **Planning time ends at the geometric path.** Post-processing is timed apart. Building the collision model of a scene and loading a model are not counted. The first 5 queries of a run are warm-up. Each run is one process, and the learned planners run PyTorch on one thread.

## Consequences

- Differences in the results come from the planners, not from the post-processing.
- Shortcut and prune takes about three quarters of the RRT-Connect planning time. C2 therefore compares MoveFree-IL-Hybrid largely with the shortening. The search time alone is reported for information.
- Learned candidates are not shortcut. A repaired stretch is only pruned ([0007](0007-il-hybrid-repair-and-fallback.md)).
- TOPP-RA is time-optimal along the given path, not globally.

Sources: the decision log entries of 2026-11-27, 2026-11-30, 2026-12-01 (full rationale: [docs/DECISIONS.md at 17a6776](https://github.com/rparak/MoveFree/blob/17a6776d1cc3cfd6769fb1f1ebde9bb220b18dbd/docs/DECISIONS.md)).
