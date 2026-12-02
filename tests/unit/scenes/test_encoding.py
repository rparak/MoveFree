"""Tests of the fixed-size scene encoding."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from movefree.config import MAX_OBSTACLES
from movefree.scenes import (
    SLOT_EXTENTS,
    SLOT_FLAG,
    SLOT_GEOMETRY,
    SLOT_POSITION,
    SLOT_SIZE,
    SLOT_YAW,
    Obstacle,
    Scene,
    canonical_yaw,
    decode_scene,
    encode_scene,
    encoding_size,
    sort_obstacles,
)
from movefree.scenes.encoding import horizontal_distance, wrap_angle

BASE = (0.0, 0.0, 0.0)
Q_START = (0.1, 0.2, 0.3)
Q_GOAL = (1.1, 1.2, 1.3)

NEAR = Obstacle(position=(0.3, 0.0, 0.2), size=(0.02, 0.2, 0.4), yaw=0.2)
MIDDLE = Obstacle(position=(0.0, -0.45, 0.15), size=(0.05, 0.3, 0.3), yaw=-1.4)
FAR = Obstacle(position=(-0.6, 0.1, 0.25), size=(0.1, 0.5, 0.5), yaw=3.0)


def slot(encoding: np.ndarray, index: int, dof: int = 3) -> np.ndarray:
    start = 2 * dof + index * SLOT_SIZE
    return encoding[start : start + SLOT_SIZE]


def test_encoding_has_a_fixed_size() -> None:
    assert encoding_size(6) == 6 + 6 + 3 * 9
    for count in range(MAX_OBSTACLES + 1):
        scene = Scene(q_start=Q_START, q_goal=Q_GOAL, obstacles=(NEAR, MIDDLE, FAR)[:count])
        assert encode_scene(scene, BASE).shape == (encoding_size(3),)


def test_configurations_come_first() -> None:
    encoding = encode_scene(Scene(q_start=Q_START, q_goal=Q_GOAL, obstacles=()), BASE)

    assert encoding[:3].tolist() == list(Q_START)
    assert encoding[3:6].tolist() == list(Q_GOAL)


def test_slot_holds_position_size_yaw_and_flag() -> None:
    encoding = encode_scene(Scene(q_start=Q_START, q_goal=Q_GOAL, obstacles=(NEAR,)), BASE)

    assert slot(encoding, 0).tolist() == pytest.approx(
        [0.3, 0.0, 0.2, 0.02, 0.2, 0.4, math.sin(0.2), math.cos(0.2), 1.0]
    )


def test_unused_slots_are_zero_and_marked_absent() -> None:
    encoding = encode_scene(Scene(q_start=Q_START, q_goal=Q_GOAL, obstacles=(NEAR,)), BASE)

    assert not slot(encoding, 1).any()
    assert not slot(encoding, 2).any()
    assert [slot(encoding, index)[-1] for index in range(3)] == [1.0, 0.0, 0.0]


def test_obstacles_are_sorted_by_distance_from_the_base_in_any_input_order() -> None:
    encodings = [
        encode_scene(Scene(q_start=Q_START, q_goal=Q_GOAL, obstacles=order), BASE)
        for order in itertools.permutations((FAR, NEAR, MIDDLE))
    ]

    assert all(np.array_equal(encodings[0], other) for other in encodings[1:])
    assert slot(encodings[0], 0)[:3].tolist() == pytest.approx(list(NEAR.position))
    assert slot(encodings[0], 1)[:3].tolist() == pytest.approx(list(MIDDLE.position))
    assert slot(encodings[0], 2)[:3].tolist() == pytest.approx(list(FAR.position))


def test_distance_is_horizontal_and_relative_to_the_base() -> None:
    base = (1.0, 1.0, 0.5)
    high_but_near = Obstacle(position=(1.1, 1.0, 5.0), size=(0.1, 0.1, 0.1), yaw=0.0)
    low_but_far = Obstacle(position=(1.0, 1.4, 0.5), size=(0.1, 0.1, 0.1), yaw=0.0)

    assert horizontal_distance(high_but_near, base) == pytest.approx(0.1)
    assert sort_obstacles((low_but_far, high_but_near), base) == (high_but_near, low_but_far)
    encoding = encode_scene(
        Scene(q_start=Q_START, q_goal=Q_GOAL, obstacles=(low_but_far, high_but_near)), base
    )
    assert slot(encoding, 0)[:3].tolist() == pytest.approx([0.1, 0.0, 4.5])
    assert slot(encoding, 1)[:3].tolist() == pytest.approx([0.0, 0.4, 0.0])


def test_equal_distances_are_ordered_deterministically() -> None:
    left = Obstacle(position=(0.0, 0.5, 0.2), size=(0.1, 0.1, 0.1), yaw=0.0)
    right = Obstacle(position=(0.0, -0.5, 0.2), size=(0.1, 0.1, 0.1), yaw=0.0)

    assert sort_obstacles((left, right), BASE) == sort_obstacles((right, left), BASE)


def test_a_box_turned_by_half_a_turn_has_the_same_encoding() -> None:
    turned = Obstacle(position=FAR.position, size=FAR.size, yaw=wrap_angle(FAR.yaw + math.pi))

    first = encode_scene(Scene(q_start=Q_START, q_goal=Q_GOAL, obstacles=(FAR,)), BASE)
    second = encode_scene(Scene(q_start=Q_START, q_goal=Q_GOAL, obstacles=(turned,)), BASE)

    assert np.allclose(first, second, atol=1e-12)


@pytest.mark.parametrize(
    ("position", "yaw", "expected"),
    [
        # Obstacle on the +x axis: the thickness axis must point toward +x.
        ((0.5, 0.0, 0.2), 0.3, 0.3),
        ((0.5, 0.0, 0.2), 0.3 - math.pi, 0.3),
        ((0.5, 0.0, 0.2), math.pi / 2, math.pi / 2),
        ((0.5, 0.0, 0.2), -math.pi / 2, math.pi / 2),
        # Obstacle on the -x axis: the thickness axis must point toward -x.
        ((-0.5, 0.0, 0.2), 0.3, 0.3 - math.pi),
        ((-0.5, 0.0, 0.2), math.pi, math.pi),
        # Obstacle on the base axis: yaw from (-pi/2, pi/2].
        ((0.0, 0.0, 0.2), 2.0, 2.0 - math.pi),
    ],
)
def test_canonical_yaw_points_the_thickness_axis_away_from_the_base(
    position: tuple[float, float, float], yaw: float, expected: float
) -> None:
    obstacle = Obstacle(position=position, size=(0.1, 0.2, 0.3), yaw=yaw)

    assert canonical_yaw(obstacle, BASE) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("angle", "expected"),
    [
        (0.0, 0.0),
        (math.pi, math.pi),
        (-math.pi, math.pi),
        (3 * math.pi, math.pi),
        (math.pi + 0.1, -math.pi + 0.1),
        (-math.pi - 0.1, math.pi - 0.1),
        (7.0, 7.0 - 2 * math.pi),
    ],
)
def test_wrap_angle_maps_into_the_half_open_turn(angle: float, expected: float) -> None:
    assert wrap_angle(angle) == pytest.approx(expected)


def test_slot_layout_names_every_value_of_a_slot_once() -> None:
    encoding = encode_scene(Scene(q_start=Q_START, q_goal=Q_GOAL, obstacles=(NEAR,)), BASE)
    values = slot(encoding, 0)

    assert values[SLOT_POSITION].tolist() == pytest.approx(list(NEAR.position))
    assert values[SLOT_EXTENTS].tolist() == pytest.approx(list(NEAR.size))
    assert values[SLOT_YAW].tolist() == pytest.approx([math.sin(0.2), math.cos(0.2)])
    assert values[SLOT_FLAG] == 1.0
    assert values[SLOT_GEOMETRY].tolist() == [*values[SLOT_POSITION], *values[SLOT_EXTENTS]]
    indices = np.arange(SLOT_SIZE)
    covered = [*indices[SLOT_POSITION], *indices[SLOT_EXTENTS], *indices[SLOT_YAW], SLOT_FLAG]
    assert sorted(covered) == indices.tolist()


@pytest.mark.parametrize("base", [BASE, (0.2, -0.1, 0.05)])
@pytest.mark.parametrize("count", range(MAX_OBSTACLES + 1))
def test_decoded_scene_has_the_encoding_it_was_made_from(
    base: tuple[float, float, float], count: int
) -> None:
    scene = Scene(q_start=Q_START, q_goal=Q_GOAL, obstacles=(FAR, NEAR, MIDDLE)[:count])
    encoding = encode_scene(scene, base)

    decoded = decode_scene(encoding, base)

    assert decoded.q_start == Q_START
    assert decoded.q_goal == Q_GOAL
    assert decoded.seed is None
    # The obstacles come back nearest first, the same boxes up to the last bit.
    expected = sort_obstacles(scene.obstacles, base)
    assert len(decoded.obstacles) == count
    for obstacle, original in zip(decoded.obstacles, expected, strict=True):
        assert obstacle.position == pytest.approx(original.position, abs=1e-15)
        assert obstacle.size == original.size
        assert obstacle.yaw == pytest.approx(canonical_yaw(original, base), abs=1e-15)
    assert encode_scene(decoded, base) == pytest.approx(encoding, abs=1e-15)


def test_decoded_box_is_the_same_box_when_its_yaw_was_given_half_a_turn_away() -> None:
    turned = Obstacle(position=NEAR.position, size=NEAR.size, yaw=NEAR.yaw - math.pi)

    first = decode_scene(encode_scene(Scene(Q_START, Q_GOAL, (NEAR,)), BASE), BASE)
    second = decode_scene(encode_scene(Scene(Q_START, Q_GOAL, (turned,)), BASE), BASE)

    assert first.obstacles[0].yaw == pytest.approx(NEAR.yaw)
    assert second.obstacles[0].yaw == pytest.approx(NEAR.yaw)


def test_what_is_not_an_encoding_is_not_decoded() -> None:
    encoding = encode_scene(Scene(q_start=Q_START, q_goal=Q_GOAL, obstacles=(NEAR,)), BASE)

    for wrong_shape in (encoding[:-1], encoding[None, :], np.zeros(MAX_OBSTACLES * SLOT_SIZE)):
        with pytest.raises(ValueError, match="not the encoding of a scene"):
            decode_scene(wrong_shape, BASE)
    half_present = encoding.copy()
    half_present[2 * 3 + SLOT_FLAG] = 0.5
    with pytest.raises(ValueError, match="presence flag of a slot must be 0 or 1, got 0.5"):
        decode_scene(half_present, BASE)
