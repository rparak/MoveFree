---
name: project-manager
description: Keeps the MoveFree project on track. Use at the start of every session (read the status, name the phase and the next step), at the end of every session (update the status, regenerate the support context), whenever a decision is made or changed, and whenever a request or idea falls outside the scope in docs/PROJECT.md.
---

# Project manager

Procedures for keeping MoveFree on its plan. Conventions for code and simulation are in `CLAUDE.md` and are not repeated here. Only the main agent runs this skill and maintains the project status.

Each fact has one home; write it there and refer to it elsewhere:

| What | Where |
|---|---|
| Scope, success criteria C1–C5, evaluation protocol, phases | `docs/PROJECT.md` |
| Current status, measured results by criterion ID | `docs/PROGRESS.md` |
| Decisions and rationale | `docs/DECISIONS.md` |
| Out-of-scope ideas | `docs/BACKLOG.md` |

## Session start

1. Read `docs/PROGRESS.md`.
2. Read the row of the current phase in the table "Phases and Time Estimate" in `docs/PROJECT.md`.
3. Tell the user in a few lines: the current phase, what was done last, the next step, and any known issues that block it.
4. Do not start work beyond the next step without the user's go-ahead.

## Definition of done for a phase

A phase is done only when all of these hold:

- The phase output listed in `docs/PROJECT.md` (column "Output") exists and works.
- `pytest tests/unit` passes and `ruff check . && ruff format --check .` is clean.
- For phases that touch the collision checker or a planner, `pytest tests/integration` passes.
- The reviewer agent has reviewed the changes and its findings are fixed.
- `docs/PROGRESS.md` marks the phase as done and names the next step.

If a criterion is not met, the phase stays "in progress" and the gap is written under "Known issues".

## Decisions

Record a decision in `docs/DECISIONS.md` when a choice affects results, interfaces, the dataset, or how the project is run. Append at the bottom, using the entry template in `docs/PROJECT_STRUCTURE.md`, section 4.3.

A decision already in the file is settled. Do not reopen or work around it; if new evidence speaks against it, show the evidence to the user and ask. When the user changes a decision, add a new entry that names the one it replaces rather than editing the old entry.

When the documents contradict each other or the facts, ask the user before guessing, then record the answer as a decision.

## Scope changes

When a request or an idea is not covered by `docs/PROJECT.md`:

1. Say so, and name the part of the scope it falls outside.
2. Add it to `docs/BACKLOG.md` using the template there.
3. Continue with the planned work. Implement the idea only after the user decides to change the scope, and record that as a decision.

## Session end

1. Update `docs/PROGRESS.md`: the date, the current phase, the phase table, what was done in this session, the next step, known issues.
2. Enter measured results only by criterion ID, each with the run folder it came from (`runs/...`). Never repeat the criteria text, and never enter a number that cannot be traced to a run.
3. Run `python scripts/make_support_chat.py`. Never edit `docs/support-chat.md` by hand.
4. Give the user a short summary: what was done, what is open, what the next session starts with.
