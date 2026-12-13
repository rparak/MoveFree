# 0006. Homotopy classes and the scene encoding

Status: Accepted

## Context

Multimodality is measured by homotopy classes, the ways in which a path passes the box. The definition must be computable without a tuning parameter. The network needs an input of fixed size, and the same scene must always give the same input.

## Decision

**Homotopy class,** from the tool center point (TCP) path seen from above:
- If the TCP crosses the footprint of the box, the label is **over** or **under**, by the tool height against the box center at the first crossing.
- Otherwise the sign of the total turn around the box center decides. Clockwise seen from above is **left**, counter-clockwise is **right**.
- A first or last stretch with the start or goal above or below the box is left out.
- The class is the tuple of labels, one per obstacle, nearest to the base first.

**Scene encoding:** start and goal (6 + 6 joint angles) and 3 obstacle slots of 9 values. A slot holds the position relative to the base (3), the size (3), the yaw as sine and cosine (2) and a presence flag (1). That is 39 values for the UR5e. An empty slot is zeros with the flag off.
- Obstacles are sorted by the horizontal distance of their center from the base.
- Of the two equivalent yaws of a box, the one whose thickness axis points away from the base is used.

**`tool_frame`** (`data.encoding`) appends 24 values: the tool at start, goal and the middle of the direct motion, and each box in a frame at that middle. It is a switch, off by default.

## Consequences

- A label describes the tool only. The arm can reach over a box while the tool passes beside it.
- Left and right are relative to the direction of the motion.
- Scenes have one box. The two spare slots keep the input fixed for scenes with more boxes.
- `tool_frame` did not change success by more than the spread of the training seeds.

Sources: the decision log entries of 2026-11-27, 2026-11-29, 2026-11-30, 2026-12-04, 2026-12-05 (full rationale: [docs/DECISIONS.md at 17a6776](https://github.com/rparak/MoveFree/blob/17a6776d1cc3cfd6769fb1f1ebde9bb220b18dbd/docs/DECISIONS.md)).
