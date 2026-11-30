"""Minimal reproduction: MuJoCo reports no collision for a capsule through a thin box.

A capsule of radius 0.05 m lies along the x-axis from x = -0.2 m to x = 0.2 m. A
box of 0.04 m x 0.5 m x 0.5 m is centered at the origin, so the capsule passes
straight through its two large faces with both ends outside. The two geoms
overlap, yet ``mj_geomDistance`` returns a positive distance and ``mj_forward``
generates no contact.

The script uses plain MuJoCo only, no MoveFree code, so it can be attached to an
upstream report. MoveFree works around the behaviour in
``movefree.collision.geometry`` (docs/DECISIONS.md, 2026-11-30).

Usage:
    python scripts/repro_mujoco_box_capsule.py
"""

from __future__ import annotations

import sys

import mujoco

CAPSULE_RADIUS = 0.05
CAPSULE_HALF_LENGTH = 0.2
BOX_HALF_EXTENTS = (0.02, 0.25, 0.25)
# Distance up to which mj_geomDistance measures [m].
DISTANCE_CUTOFF = 1.0
# Shifts of the capsule along its own axis [m], to show where the result changes sign.
AXIS_SHIFTS = (0.0, 0.1, 0.19, 0.25, 0.3)

# The quaternion turns the capsule axis from z to x.
MODEL_XML = f"""
<mujoco>
  <worldbody>
    <geom name="box" type="box" size="{" ".join(str(value) for value in BOX_HALF_EXTENTS)}"/>
    <body name="capsule_body">
      <freejoint/>
      <geom name="capsule" type="capsule" size="{CAPSULE_RADIUS} {CAPSULE_HALF_LENGTH}"
            quat="0.7071067811865476 0 0.7071067811865476 0"/>
    </body>
  </worldbody>
</mujoco>
"""


def axis_length_inside_box(shift: float) -> float:
    """Length of the capsule axis that lies inside the box.

    Args:
        shift: Position of the capsule center along the x-axis [m].

    Returns:
        The overlap of the axis with the box along x [m].
    """
    start, end = shift - CAPSULE_HALF_LENGTH, shift + CAPSULE_HALF_LENGTH
    return max(0.0, min(end, BOX_HALF_EXTENTS[0]) - max(start, -BOX_HALF_EXTENTS[0]))


def measure(shift: float) -> tuple[float, int]:
    """Asks MuJoCo for the capsule-to-box distance and the number of contacts.

    Args:
        shift: Position of the capsule center along the x-axis [m].

    Returns:
        The signed distance from ``mj_geomDistance`` [m] and the contact count
        after ``mj_forward``.
    """
    model = mujoco.MjModel.from_xml_string(MODEL_XML)
    data = mujoco.MjData(model)
    data.qpos[:3] = (shift, 0.0, 0.0)
    mujoco.mj_forward(model, data)
    distance = mujoco.mj_geomDistance(
        model, data, model.geom("capsule").id, model.geom("box").id, DISTANCE_CUTOFF, None
    )
    return distance, int(data.ncon)


def is_reproduced() -> bool:
    """Tells whether MuJoCo misses the collision of the centered capsule.

    Returns:
        True if the distance is positive and there is no contact although the
        capsule passes through the box.
    """
    distance, contacts = measure(0.0)
    return distance > 0.0 and contacts == 0


def main() -> int:
    """Prints MuJoCo's distance and contact count next to the true overlap.

    Returns:
        Process exit code, always 0; the verdict is printed.
    """
    print(f"MuJoCo {mujoco.__version__}")
    print("shift [m] | axis inside box [m] | mj_geomDistance [m] | contacts")
    for shift in AXIS_SHIFTS:
        distance, contacts = measure(shift)
        overlap = axis_length_inside_box(shift)
        print(f"{shift:9.2f} | {overlap:19.2f} | {distance:+19.4f} | {contacts:8d}")

    if is_reproduced():
        print(
            "\nREPRODUCED: the centered capsule passes through the box, but the distance is "
            "positive and there is no contact."
        )
    else:
        print("\nNOT REPRODUCED: MuJoCo reports a collision for the centered capsule.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
