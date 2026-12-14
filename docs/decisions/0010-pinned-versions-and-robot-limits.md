# 0010. Pinned versions and robot limits

Status: Accepted

## Context

Collision verdicts and trajectory durations depend on the library versions and on the limits of the robot. MuJoCo 4.1 changed `mj_geomDistance` for a capsule through a box, which the collision checker works around ([0004](0004-one-shared-collision-checker.md)). An open toppra range resolves to different releases on macOS and Linux. The UR5e datasheet gives no acceleration limits, since the robot is limited by joint torque.

## Decision

- **MuJoCo 4.0.1**, exactly (`mujoco==4.0.1`). The pin also fixes its binary parts.
- **toppra 0.6.3** on every platform. It is the newest release that installs on macOS arm64.
- **torch 2.15.0.** Training runs on the CPU by default.
- **The UR5e model** comes from MuJoCo Menagerie at commit `fb36886b3023db08c198264e1e9956ab202c3e3b`. `scripts/fetch_models.py` downloads it and checks every file against its git blob hash. The MJCF and the meshes are not changed.
- **Limits** (`configs/robots/ur5e.yaml`):
  - Positions ±360° and velocities 180°/s for all joints, from the datasheet.
  - The elbow at ±180°, as in the Menagerie MJCF and the official UR description. The upper arm blocks a wider range, and the full range would split the planning space in two.
  - An acceleration of 5.0 rad/s² for all six joints, the conservative value of the official `ur_moveit_config`.

## Consequences

- Every result comes from one set of versions.
- toppra 0.6.3 is a source distribution, so an install needs a C compiler.
- A test pins the MuJoCo 4.0.1 distance behaviour. It fails if an upgrade changes it, and an upgrade means making the results again.
- Trajectory durations depend on the acceleration limit. The value is the same for every method, and it is not the hardware maximum.
- Updating the robot model is an explicit change of the commit hash in the robot config.

Sources: the decision log entries of 2026-11-27, 2026-11-29, 2026-12-01, 2026-12-02, 2026-12-05 (full rationale: [docs/DECISIONS.md at 17a6776](https://github.com/rparak/MoveFree/blob/17a6776d1cc3cfd6769fb1f1ebde9bb220b18dbd/docs/DECISIONS.md)).
