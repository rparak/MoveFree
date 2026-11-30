# Backlog

Ideas and requests that are outside the current scope in `docs/PROJECT.md`. Nothing here is planned work; an item moves into a phase only by a decision recorded in `docs/DECISIONS.md`. Newest entries at the bottom.

Entry template:

```markdown
## YYYY-MM-DD – Idea title
- **Idea:** ...
- **Why it is out of scope now:** ...
- **Revisit when:** ...
```

## 2026-11-30 – Report the capsule-through-box distance issue to MuJoCo
- **Idea:** report upstream that MuJoCo 4.0.1 returns a positive `mj_geomDistance` and generates no contact for a capsule that passes through a wide, thin box with both ends outside. `scripts/repro_mujoco_box_capsule.py` is a minimal reproduction with plain MuJoCo; before reporting, check the MuJoCo issue tracker and the latest release for an existing report or fix.
- **Why it is out of scope now:** MoveFree works around the behaviour in `movefree.collision.geometry` (`docs/DECISIONS.md`, 2026-11-30), so no result depends on a fix. Filing the report is the owner's step.
- **Revisit when:** before the first release, and at every MuJoCo upgrade: if the unit test `test_mujoco_misreports_a_capsule_through_a_plate` fails, the behaviour has changed and the workaround can be reconsidered.

## 2026-11-30 – The goal as a pose instead of joint angles
- **Idea:** let a planner end at any joint angles that put the robot in the goal pose, in particular a full turn of a joint away from the given goal. With joint ranges of two full turns the same pose exists at several joint angles, and in the first OOD surveys 146 of 167 goals that were proven unreachable had such an equivalent on the side of the start (`runs/2026-11-30_1749_analysis_ood_1_obstacle`).
- **Why it is out of scope now:** `docs/PROJECT.md` defines the task as a motion from a configuration A to a configuration B, and the shared interface `plan(q_start, q_goal, scene, time_budget)`, the model input and the success check all take B as joint angles. The owner chose to have the scene generator replace goals that are proven unreachable instead (`docs/DECISIONS.md`, 2026-11-30).
- **Revisit when:** the planner is used for goals given as tool poses, or the remaining unsolved OOD scenes turn out to be of this kind.

## 2026-11-30 – Scenes with 1–3 obstacles
- **Idea:** scenes with up to three obstacles, as the project description first planned: the box on the direct path plus one or two further boxes, for example on the tool positions of other fractions of the motion or near the first path around the box.
- **Why it is out of scope now:** the owner changed the scene design to one box on the direct path (`docs/DECISIONS.md`, 2026-11-30). The first surveys with 1–3 obstacles showed that the additional obstacles rarely lay between start and goal and got the same label from nearly every planner seed. The scene encoding keeps its three slots, so the model input does not change if this is taken up.
- **Revisit when:** the models work on scenes with one box and the question is how they scale to more clutter.

## 2026-11-30 – OOD sets that shift one factor each
- **Idea:** two further OOD sets for the evaluation, each of which differs from the training scenes in one factor only: one with larger boxes only (size from the OOD ranges; yaw and place on the path as in training), and one with the yaw and the place on the path only (from the OOD ranges; box sizes as in training). The OOD set of today shifts all of them at once, so a failure on it cannot be attributed to the size, the yaw or the place of the box.
- **Why it is out of scope now:** `docs/PROJECT.md` defines one OOD set (`configs/scenes/ood.yaml`) and the evaluation protocol with three scene sets. The two sets need only two more scene configs, but they add two columns to every result table.
- **Revisit when:** the evaluation is prepared in phase 5, or as soon as a model fails on the OOD set and the cause is asked for.

## 2026-11-30 – Filament renderer for pictures and videos
- **Idea:** draw scenes with the Filament renderer of MuJoCo instead of the classic one. In a time-boxed trial it rendered the four example scenes offscreen on the development machine without new dependencies (`runs/2026-11-30_2245_filament_trial`): shadow edges are smooth where the classic renderer shows steps, and an image took 6–8 ms instead of 33–62 ms (timed in the trial, not stored in the run).
- **Why it is out of scope now:** it needs a second, hand-tuned look. The lights of the model have no intensity for Filament, so its fallback lighting, the exposure and the colour handling were set by hand, and the box, the path and the background still differ from the palette. In MuJoCo 4.0.1 the Python helper `mujoco.rendering.filament.renderer` does not import on Python 3.11 and the decoration helper rejects the visualization types, so the trial builds everything from `mujoco.mjrf` by hand; the viewer window was not tried. The owner keeps the classic renderer as the default.
- **Revisit when:** a video of many frames is made (phase 5), or a MuJoCo release makes the Python helpers work.
