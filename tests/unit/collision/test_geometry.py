"""Tests of the segment-through-box test against independent geometry."""

from __future__ import annotations

from collections.abc import Callable

import mujoco
import numpy as np
import pytest

from movefree.collision import segments_cross_boxes

HALF = np.array([[0.02, 0.25, 0.25]])


def crosses(start: list[float], end: list[float], half: np.ndarray = HALF) -> bool:
    return bool(segments_cross_boxes(np.array([start], float), np.array([end], float), half)[0])


@pytest.mark.parametrize(
    ("start", "end", "expected"),
    [
        # Straight through the plate, both ends outside.
        ([-0.2, 0.0, 0.0], [0.2, 0.0, 0.0], True),
        ([0.2, 0.1, -0.1], [-0.2, -0.1, 0.1], True),
        # One end inside, and both ends inside.
        ([0.0, 0.0, 0.0], [0.5, 0.0, 0.0], True),
        ([0.01, 0.1, 0.1], [-0.01, -0.1, -0.1], True),
        # In front of the plate, pointing at it but too short.
        ([-0.5, 0.0, 0.0], [-0.03, 0.0, 0.0], False),
        # Pointing away from the plate.
        ([0.03, 0.0, 0.0], [0.5, 0.0, 0.0], False),
        # Beside the plate, parallel to its face.
        ([0.03, -0.5, 0.0], [0.03, 0.5, 0.0], False),
        ([0.0, -0.5, 0.3], [0.0, 0.5, 0.3], False),
        # Parallel to the face and inside the plate.
        ([0.0, -0.5, 0.0], [0.0, 0.5, 0.0], True),
        # Past a corner.
        ([-0.2, 0.3, 0.0], [0.2, 0.26, 0.0], False),
        ([-0.2, 0.3, 0.0], [0.2, 0.0, 0.0], True),
        # A segment of zero length is a point.
        ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], True),
        ([0.1, 0.0, 0.0], [0.1, 0.0, 0.0], False),
        # Touching a face counts as crossing.
        ([-0.2, 0.0, 0.0], [-0.02, 0.0, 0.0], True),
    ],
)
def test_known_segments(start: list[float], end: list[float], expected: bool) -> None:
    assert crosses(start, end) is expected
    assert crosses(end, start) is expected


def test_every_segment_is_tested_against_its_own_box() -> None:
    start = np.array([[-0.2, 0.0, 0.0], [-0.2, 0.0, 0.0]])
    end = np.array([[0.2, 0.0, 0.0], [0.2, 0.0, 0.0]])
    half = np.array([[0.02, 0.25, 0.25], [0.02, 0.25, 0.25]])
    # Shift the second segment sideways, past the edge of its box.
    start[1] += [0.0, 0.3, 0.0]
    end[1] += [0.0, 0.3, 0.0]

    assert segments_cross_boxes(start, end, half).tolist() == [True, False]


def test_empty_input_gives_an_empty_result() -> None:
    empty = np.zeros((0, 3))

    assert segments_cross_boxes(empty, empty, empty).shape == (0,)


def test_agrees_with_the_independent_distance_on_random_segments(
    box_distance: Callable[[np.ndarray, np.ndarray, np.ndarray], float],
) -> None:
    rng = np.random.default_rng(0)
    count = 3000
    start = rng.uniform(-0.4, 0.4, size=(count, 3))
    end = rng.uniform(-0.4, 0.4, size=(count, 3))
    half = rng.uniform([0.01, 0.1, 0.1], [0.05, 0.35, 0.35], size=(count, 3))

    crossing = segments_cross_boxes(start, end, half)

    distances = np.array([box_distance(start[i], end[i], half[i]) for i in range(count)])
    # Segments that graze the box within rounding are not decisive.
    decisive = (distances == 0.0) | (distances > 1e-9)
    assert np.array_equal(crossing[decisive], distances[decisive] == 0.0)
    assert 500 < crossing.sum() < 2500


def test_mujoco_misreports_a_capsule_through_a_plate() -> None:
    # The reason for segments_cross_boxes: MuJoCo reports a positive distance and no contact
    # for a capsule that is skewered through a wide plate. If this test fails after a MuJoCo
    # upgrade, the upstream behaviour has changed and the workaround can be reconsidered.
    model = mujoco.MjModel.from_xml_string(
        """
        <mujoco>
          <worldbody>
            <geom name="plate" type="box" size="0.02 0.25 0.25"/>
            <body><freejoint/>
              <geom name="capsule" type="capsule" fromto="-0.2 0 0 0.2 0 0" size="0.05"/>
            </body>
          </worldbody>
        </mujoco>
        """
    )
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    distance = mujoco.mj_geomDistance(
        model, data, model.geom("capsule").id, model.geom("plate").id, 1.0, None
    )

    assert distance > 0.0
    assert data.ncon == 0
    assert crosses([-0.2, 0.0, 0.0], [0.2, 0.0, 0.0])
