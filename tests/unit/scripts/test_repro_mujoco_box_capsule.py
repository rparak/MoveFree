"""Tests of scripts/repro_mujoco_box_capsule.py."""

from __future__ import annotations

from collections.abc import Callable
from types import ModuleType

import pytest


@pytest.fixture(scope="module")
def repro(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("repro_mujoco_box_capsule")


@pytest.mark.parametrize(
    ("shift", "expected"),
    [(0.0, 0.04), (0.1, 0.04), (0.19, 0.03), (0.22, 0.0), (0.3, 0.0), (-0.19, 0.03)],
)
def test_axis_overlap_is_computed_from_the_geometry(
    repro: ModuleType, shift: float, expected: float
) -> None:
    assert repro.axis_length_inside_box(shift) == pytest.approx(expected)


def test_capsule_far_from_the_box_is_measured_correctly(repro: ModuleType) -> None:
    # Centered 0.5 m away along x: the near end of the axis is at x = 0.3, the box face at
    # x = 0.02, the radius 0.05.
    distance, contacts = repro.measure(0.5)

    assert distance == pytest.approx(0.3 - 0.02 - 0.05)
    assert contacts == 0


def test_script_reports_the_behaviour_of_the_installed_mujoco(
    repro: ModuleType, capsys: pytest.CaptureFixture[str]
) -> None:
    assert repro.main() == 0

    output = capsys.readouterr().out
    assert output.startswith("MuJoCo ")
    verdict = "REPRODUCED" if repro.is_reproduced() else "NOT REPRODUCED"
    assert f"\n{verdict}: " in output
    assert ("\nNOT REPRODUCED" in output) is not repro.is_reproduced()
