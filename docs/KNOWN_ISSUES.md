# Known issues

The known limits of MoveFree v1.0. Planned work is listed under [Future work](SPEC.md#future-work).

## Results

- **Unsolved scenes cap every method.** 9 scenes of "OOD size and yaw" (seeds 130013, 130048, 130149, 130384, 130536, 130558, 130585, 130865 and 130904) are solved by no method, also with 200,000 samples, though none is proven unsolvable. They stay in the set and count as failures, so 99.1 % is the ceiling of that set. The final test and "OOD place" have none.
- **MoveFree-IL drops out of distribution.** MoveFree-IL (CVAE) solves 86.5 % of the final test but 47.4 % of "OOD size and yaw" and 69.0 % of "OOD place". MoveFree-IL-Hybrid (CVAE) recovers by repair and fallback, and on "OOD size and yaw" its 95th percentile of planning time (740 ms) comes close to that of RRT-Connect (801 ms).
- **"Under" is rare.** 5.1 % of the paths of the dataset pass under the box. With 16 samples the CVAE covers this class in about 19 % of the test scenes where the expert found it, against 62–64 % for the other classes.
- **Repaired paths take longer to execute.** A repaired path keeps the 16 waypoints of its candidate and the pruned ways of its repair, and is not pruned as a whole. Its trajectory takes 0.6 to 1.0 s longer at the median than that of RRT-Connect in the same scenes, depending on the set ([path quality](SPEC.md#path-quality)).
- **The timings come from one machine,** with the model on its CPU ([the machine](SPEC.md#evaluation-protocol)). The planning time of RRT-Connect is mostly shortcut and prune, about 3.5 times its search, so C2 compares MoveFree-IL-Hybrid largely with that step.

## Collision checking and trajectories

- **The safety margin holds at samples.** Paths and trajectories keep 0.01 m at samples at most 0.5° apart per joint, and can come closer between two samples. The measured dips are at most about 0.1 mm.
- **MuJoCo 4.0.1 misreports a capsule through a box.** `mj_geomDistance` gives a positive distance when the axis of a capsule passes through a wide, thin box. The checker has its own test for this pair, and it refuses any other collision shape than capsules and boxes. A test pins the behaviour, so an upgrade of MuJoCo fails it ([ADR 0004](decisions/0004-one-shared-collision-checker.md)).
- **TOPP-RA holds the limits at its grid points only.** The post-processing plans for 98 % of the limits, checks every trajectory densely and slows down one that still exceeds a limit; a slowed trajectory is not time-optimal along its path. In the final runs this happened only to MoveFree-IL-Hybrid: 9 of 3,000 trajectories on the final test, 26 on "OOD size and yaw" and 22 on "OOD place". It changes the duration, not the planning time.
- **The judge samples a trajectory without a bound on the number of samples.** A trajectory far outside the joint limits would be sampled densely over its whole length. The shared post-processing never makes one; only a planner that times its motion outside it could.

## Data and training

- **Shortcut and prune changes the class of about one path in ten,** mostly toward "over". The dataset is labelled after shortcut and prune; the labels before it are stored next to them.
- **Model selection is noisy.** The validation success moves from pass to pass, so the model is selected on 300 scenes and not before the end of the KL warm-up. For the MSE baseline, any of 8 on these scenes moves without a trend between about 7 % and 20 %.
- **Training loss and success diverge.** A lower training loss did not mean a higher success, which is why the model is selected by validation success ([TRAINING.md](TRAINING.md#how-the-model-is-chosen)).
- **Some goals take seconds to reject.** Proving a goal unreachable costs several seconds per scene (up to about 10 s), against a few hundredths of a second for a reachable one. The dataset and survey timings were taken with many processes in parallel and are not benchmark timings.

## Rendering and platforms

- **Rendering tests need a graphics context.** They are skipped on a machine without one. On Linux without a display, MuJoCo renders through OSMesa (`sudo apt install libosmesa6`, `MUJOCO_GL=osmesa`), as the integration tests in CI do. The two rendering tests of the unit tests are skipped in the CI of pushes and pull requests, and run in the weekly workflow and on a local machine. Mesa no longer develops OSMesa, and on recent Ubuntu `libosmesa6` comes from a compatibility package. If it goes away, CI has to render through another backend, such as EGL.
- **toppra 0.6.3 has no wheel for macOS or Linux** and is built from source, so an install needs a C compiler.
- **The classic MuJoCo renderer has no soft shadows.** In the viewer window an edge of the box shows through the ghost of the robot in front of it. A window of another shape than 16:9 shows more or less at its sides than the framing assumes.
- **The first image a renderer draws differs from later ones;** it is dropped, and images are compared with a small tolerance.
- **Windows is untested.**
