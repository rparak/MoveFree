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
- **Idea:** report upstream that MuJoCo 4.0.1 returns a positive `mj_geomDistance` and generates no contact for a capsule that passes through a wide, thin box with both ends outside. `scripts/repro_mujoco_box_capsule.py` is a minimal reproduction with plain MuJoCo. Before reporting, first verify against MuJoCo 4.1 whether the issue still exists: in the CI run of 2026-12-01 MuJoCo 4.1.0 reported a penetration of -0.27 m for the capsule through a plate of `tests/unit/collision/test_geometry.py`, so it may be fixed already (see "Upgrade to MuJoCo 4.1" below). If it is, there is nothing to report.
- **Why it is out of scope now:** MoveFree works around the behaviour in `movefree.collision.geometry` (`docs/DECISIONS.md`, 2026-11-30), so no result depends on a fix. Filing the report is the owner's step.
- **Revisit when:** after phase 5, with the question of the upgrade to MuJoCo 4.1, which answers whether a report is still needed (MuJoCo stays at 4.0.1 for this project, `docs/DECISIONS.md`, 2026-12-05); at the latest before the first release.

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

## 2026-12-01 – Upgrade to MuJoCo 4.1
- **Idea:** move from MuJoCo 4.0.1 to 4.1. Under 4.1.0 `mj_geomDistance` reports a penetration of -0.27 m for a capsule through a plate, where 4.0.1 reported a positive distance, so the issue that the checker works around may be fixed (CI of pull request #2 on ubuntu-latest, 2026-12-01). The steps: (1) re-check the checker's own capsule-through-box test (`movefree.collision.geometry`, `segments_cross_boxes`) against 4.1 and decide whether the checker keeps it, with the two tests that pin the behaviour of 4.0.1 (`test_mujoco_misreports_a_capsule_through_a_plate`, `test_checker_blocks_links_that_plain_mujoco_calls_free`) rewritten for what 4.1 does; (2) re-run the oracle tests, which compare the checker with geometry that does not use `mj_geomDistance`, and the whole suite on both systems; (3) measure whether scenes, paths and clearances of the stored runs stay the same under 4.1, and decide from that whether stored results (surveys, datasets, evaluation runs) need to be regenerated.
- **Why it is out of scope now:** every stored run and dataset of phases 1 and 2 was made with MuJoCo 4.0.1, and results of the compared methods must come from one version. The owner pinned the version (`docs/DECISIONS.md`, 2026-12-01).
- **Revisit when:** after phase 5. The owner keeps MuJoCo 4.0.1 for this project, including the final dataset and the final evaluation (`docs/DECISIONS.md`, 2026-12-05): 4.1 changed `mj_geomDistance`, which the tests of the checker rely on, and every stored result was made with 4.0.1.

## 2026-12-02 – Data augmentation by rotating a scene about the base axis
- **Idea:** make further training examples from a stored path by rotating its scene about the vertical axis of the robot base: joint 1 of the start, the goal and every waypoint is shifted by the angle, and the position and the yaw of the box are rotated by it. An angle is used only if joint 1 stays within its limits along the whole path, which is checked.
- **Why it is out of scope now:** `docs/PROJECT.md` defines a dataset as the paths of the expert, with no augmentation, and the first training of phase 3 uses the development dataset as it is (`docs/DECISIONS.md`, 2026-12-02).
- **Revisit when:** the learning curve of phase 3 shows that more training scenes help, next to generating a larger dataset.

## 2026-12-02 – Evaluation runs store the waypoints of every returned path
- **Idea:** `scripts/evaluate.py` stores, with every query, the waypoints of the path that the planner returned, so that a run can be judged again and rendered without planning again. Decided by the owner on 2026-12-03, on a proposal of the session: the timed trajectory is stored too, in a compact form, since the verdicts on the trajectory cannot be repeated from the waypoints alone. The form, chosen by the session as the owner asked (`docs/DECISIONS.md`, 2026-12-03): the gridpoints of the path parameter, the velocity along the path at each of them and the factor by which the trajectory was slowed down; the spline is built again from the stored waypoints with the post-processing config of the run. Whether the rebuilt trajectory is the stored one is to be shown by a test when this is implemented.
- **Why it is out of scope now:** the stored evaluation run of RRT-Connect records the verdicts, the number of waypoints and the length of every path, not the waypoints. For RRT-Connect a path is a function of its seeds and was planned again to judge it once more (`docs/DECISIONS.md`, 2026-12-02, the judge and the joint limits); for a learned model that needs its checkpoint and the same library versions.
- **Revisit when:** due before the first evaluation run of an IL model, the waypoints and the trajectory alike (decided by the owner on 2026-12-02 and 2026-12-03).

## 2026-12-04 – Comparison with other learned planners
- **Idea:** an extension after phase 5: compare MoveFree with other learned planners, each trained on the MoveFree dataset and run with the same scenes, the same judge, the same post-processing and the same 5 s limit as the methods of `docs/PROJECT.md`. The planners: MPNet, Motion Policy Networks and a diffusion planner, each alone and each wrapped in the IL-Hybrid repair; and PRM as a second classical baseline next to RRT-Connect. The methods that need a point cloud get one sampled from the MuJoCo geometry of the scene, as ground truth without perception. First step: check whether code is available for each method and under which licence.
- **Why it is out of scope now:** the current scope keeps the CVAE as the only generative model, and `docs/PROJECT.md` compares three methods only: RRT-Connect, IL (the CVAE, with the MSE baseline for criterion C4) and IL-Hybrid (owner, 2026-12-04).
- **Revisit when:** after phase 5, once the evaluation of the methods in scope is done.

## 2026-12-04 – A training loss that accounts for the clearance to the box
- **Idea:** add to the loss of a model a term that penalizes a predicted path for coming closer to the box than the safety margin: at its waypoints and at samples along its joint-space segments, for example a hinge on the margin minus the distance of the robot to the box. The loss would then reward what the judge checks, not only the distance to the expert's waypoints.
- **Why it is out of scope now:** `docs/PROJECT.md` trains both models on the expert's paths alone, with a mean squared error (and the KL term of the CVAE), and step 6 of phase 3 found that the training loss and the judged success diverge: a wider decoder and longer training lowered the training loss without raising success, while the validation loss did not fall (`docs/PROGRESS.md`, step 6; owner, 2026-12-04). A clearance term needs distances that can be differentiated with respect to the joint angles, which the collision checker does not give.
- **Evidence (2026-12-05):** the measurement of paths per scene of step 7 (`runs/2026-12-05_0815_summary_paths_per_scene`; twelve CVAE models, 900 report scenes of `development_v2`). Over 99 % of the failed samples fail at the box. Of those that fail at the box without a link through it, 23 to 35 % do not touch the box and fail only on the safety margin of 0.01 m (24.0 % at 5,000 scenes with k = 20, 34.5 % at k = 20; the range is that of the twelve models). The decoder at the mean of the posterior of an expert path, which is told which path is meant, is collision-free for only 38.4 to 55.8 % of the expert paths of a scene (the mean over the scenes, per model). The limit is how exactly the decoder places a path near the box, not the latent variable.
- **Revisit when:** the step 7 models, trained on the box along the whole direct motion, are evaluated, if the gap between the loss and the judged success remains.

## 2026-12-05 – Less fluctuation of the model between epochs
- **Idea:** let the learning rate decay during the training, or average the weights of several checkpoints (for example of the last epochs, or an exponential moving average), so that the model fluctuates less from one epoch to the next.
- **Why it is out of scope now:** the learning rate is not among the settings that `docs/PROJECT.md` tunes in phase 3, and the owner keeps it out for now (2026-12-05). The model of the final training is selected on 300 validation scenes and not before the end of the KL warm-up (`docs/DECISIONS.md`, 2026-12-05).
- **Evidence (2026-12-05):** for the three base models of k = 20 on `development_v2`, the model after the last epoch is worse than the selected one on the 900 report scenes and also on 700 of the training scenes: any of 8 79.9 % against 86.8 % on the training scenes, 74.9 % against 80.9 % on the report scenes. So the model fluctuates between epochs; overfitting alone would not lower success on the training scenes. The any-of-8 rate on 100 selection scenes moves by up to about 20 points between two validation passes. Runs: `runs/2026-12-05_1957_analysis_last_paths_k20_s0_base_s0`, `runs/2026-12-05_2012_analysis_last_paths_k20_s1_base_s1` and `runs/2026-12-05_2028_analysis_last_paths_k20_s2_base_s2`, against `runs/2026-12-05_0314_analysis_paths_k20_s0_base_s0` and the two after it.
- **Revisit when:** the selection on 300 scenes still leaves a spread of the seeds that hides the differences being measured, or before the final training if the owner takes the learning rate into scope.
