# Changelog

All notable changes to MoveFree are documented in this file. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Issue forms for bugs and proposals, and a pull-request template with its checklist. The Code of Conduct and the Security Policy are those of the account, in the repository `rparak/.github`, linked from the README, CONTRIBUTING.md and the pull-request template.

### Continuous integration

- The integration tests in CI render through OSMesa on Linux, so the rendering tests run there instead of being skipped. In CI a missing graphics context fails them.
- A weekly workflow tests `main` every Monday with the newest versions of the dependencies that `pyproject.toml` allows.
- The test markers `render` and `stored_runs` select the tests that need a graphics context or the stored runs of the release.

### Security

- CI pins every action by the SHA of its commit, checks out without keeping the credentials, and Dependabot proposes updates of the actions every week.

### Tests

- A test checks the forward kinematics of the UR5e model against the DH parameters that Universal Robots publishes, through the joint order and the tool site of the robot config.

### Documentation

- The README says what the models were trained on: what one sample is, the 399,780 expert paths of 20,000 scenes, and the shares of the sides on which they pass the box. SPEC.md adds these shares for the training split.
- The README names the command that rebuilds its results table from the released runs, with its measured time. REPRODUCE.md gives the same measured time for the rebuild in both routes.
- SPEC.md has a section on security considerations: how configs, checkpoints and release archives are read, and where vulnerabilities are reported.
- CONTRIBUTING.md describes the fork workflow, the tests and what CI runs, the tiers of a change, the checklist of a pull request, the policy on AI-assisted contributions, and the public API with its versioning and deprecation policy.
- AGENTS.md states the conventions as the code uses them: units, frames, quaternion order, joint order and the time steps.
- SPEC.md has a Reference section with the package, the public API, the configs, the pinned versions and the planner interface, and names the MuJoCo version and the Menagerie commit next to the results.
- The index of the decision records has a template for new ones, with an optional section for the considered options.

## [1.0.0] - 2026-12-14

The first release. MoveFree was developed from 2026-11-27 in six phases; the last five were merged into `main` through pull requests. The merge of the last phase, `17a6776`, is the last development state; the git history up to it holds the full record, and every stored run names the commit it was made from.

### Added

- **Scenes and collision checking** (phase 1): the UR5e from MuJoCo Menagerie with pinned joint and acceleration limits; a scene generator that places one box on the direct motion from start to goal, with two out-of-distribution sets; a scene encoding of fixed size; one shared collision checker with exact distances, a safety margin and its own test for a capsule through a box.
- **Expert, dataset and benchmark** (phase 2): RRT-Connect with shortcut and prune; homotopy labels (left, right, over, under); parallel dataset generation with a manifest; one post-processing for every method (a spline with its recheck, then TOPP-RA); the benchmark, which judges every result itself; scene rendering and replay.
- **Learned models** (phase 3): MoveFree-IL (MSE), a regression baseline, and MoveFree-IL (CVAE), which samples 16 candidate paths in one pass; training with selection by validation success; the dataset of 20,000 training scenes with every path of 20 planner seeds.
- **MoveFree-IL-Hybrid (CVAE)** (phase 4): the shortest free candidate, else a local RRT-Connect repair of the colliding stretches, else a full RRT-Connect fallback; N = 16 and a repair budget of 0.05 s chosen on validation scenes by a stated rule.
- **Evaluation** (phase 5): the final runs on the final test and both out-of-distribution sets with three model seeds, the ablations of N, of the dataset size and of the MSE baseline, the reproduction check, and the final report, in which all five success criteria C1–C5 pass.
- **The release:** `movefree.setup.load_setup()` for planning in a few lines; four examples with tests (`plan_scene.py`, `benchmark.py`, `make_dataset.py`, `train_model.py`); the guides for the benchmark, training and reproduction; the analysis of path quality from the stored runs; the specification, the decision records, the known issues and the model card.
- **Release assets:** the six final models (CVAE and MSE, seeds 0–2), the stored runs of the final report, their paths, and the report itself, each checked against a pinned SHA-256 by `scripts/fetch_models.py --release`.

### Results

- MoveFree-IL-Hybrid (CVAE) solved all 1,000 queries of the final test, as RRT-Connect (baseline) did, with a median planning time of 17.4 ms against 280 ms, 16 times lower.
- MoveFree-IL (CVAE) solved 86.5 % of the final test, 47.4 % of "OOD size and yaw" and 69.0 % of "OOD place".
- Every number, interval and run is in [docs/SPEC.md](docs/SPEC.md#results).

[Unreleased]: https://github.com/rparak/MoveFree/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/rparak/MoveFree/releases/tag/v1.0.0
