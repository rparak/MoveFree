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
