## What and why

<!-- One change: what it changes and why. -->

Closes #

**Tier** (the maintainer confirms it, see CONTRIBUTING.md): small / normal / critical

## Checks

<!-- Tick what you ran, and give the results where they are numbers. -->

- [ ] I have read the [Code of Conduct](https://github.com/rparak/.github/blob/main/CODE_OF_CONDUCT.md).
- [ ] `ruff check . && ruff format --check .` is clean and `pytest tests/unit` passes.
- [ ] `pytest tests/integration` passes, if the change touches the collision checker, a planner, the post-processing or a script.
- [ ] The final report rebuilds with `report.md` and `metrics.json` identical (docs/REPRODUCE.md, route A), if the change touches anything the report reads.
- [ ] New code has tests that fail when the code is wrong.
- [ ] The docs say what changed, where a user would notice it.
- [ ] `CHANGELOG.md` has a line under "Unreleased".
- [ ] The conventions of AGENTS.md hold: units, frames, seeds, parameters in configs, the display names of the methods.
- [ ] No published number changes, or the pull request holds the new runs and tables.

## AI assistance

- [ ] No AI tool was used.
- [ ] An AI tool was used: <!-- which tool, and for what -->. I am responsible for every line, I ran the checks above, and I can explain the change.
