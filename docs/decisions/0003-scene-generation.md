# 0003. Scenes: one box on the direct motion

Status: Accepted

## Context

A scene whose straight motion is free measures nothing. Each scene should need a way around a box that can be passed on several sides. Scenes that no planner can solve say nothing about a planner. But dropping the scenes that the expert fails would fit the test sets to the expert.

## Decision

- **Query first.** Start and goal come from restricted joint ranges: base any direction, shoulder lift −90° to 0°, elbow 0° to 150°, wrists ±90°. Their straight joint-space motion must be free without the box.
- **One box on that motion,** on the tool position at 0.2 to 0.8 of the way. Thickness 0.02–0.10 m, width and height 0.20–0.50 m, yaw ±30° from facing the base. The box may float. The direct motion collides with it by construction.
- **The floor,** the plane z = 0, is a collision object.
- **Endpoint clearance.** At start and goal the robot keeps 0.02 m from the box, the floor and itself, so the expert can plan in every scene.
- **Unreachable goals are rejected.** A grid search over the first two joints can prove that their links cannot get past the box. A pair without a proof is kept.
- **Two OOD sets,** each differing from training in one respect. "OOD size and yaw": thickness 0.10–0.20 m, width and height 0.50–0.70 m, yaw ±30° to ±60°, at the places of training. "OOD place": the boxes of training at 0.1–0.2 or 0.8–0.9 of the way.
- **No selection by the expert.** An unsolved scene stays in its set and counts as a failure of every method.

## Consequences

- Results hold for scenes of this type: one known box on the direct path.
- Unsolved scenes cap every method below 100 % on their set.
- Near the ends of the motion over 60 % of the pairs are given up and the boxes shrink. This is why training stops at 0.2–0.8.
- One of the three obstacle slots is used ([0006](0006-homotopy-classes-and-scene-encoding.md)).

Sources: the decision log entries of 2026-11-29, 2026-11-30, 2026-12-01, 2026-12-04 (full rationale: [docs/DECISIONS.md at 17a6776](https://github.com/rparak/MoveFree/blob/17a6776d1cc3cfd6769fb1f1ebde9bb220b18dbd/docs/DECISIONS.md)).
