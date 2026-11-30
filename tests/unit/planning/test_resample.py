"""Tests of resampling a path to a fixed number of waypoints."""

from __future__ import annotations

import numpy as np
import pytest

from movefree.planning import fraction_deviation, path_length, resample_path

# Segments of lengths 1 and 2, with a corner between them.
PATH = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 2.0]])


def test_every_waypoint_is_kept_and_the_new_ones_lie_on_the_segments() -> None:
    resampled = resample_path(PATH, 9)

    assert resampled.shape == (9, 2)
    # Six new waypoints: two on the segment of length 1, four on the one of length 2,
    # equally spaced on each.
    assert resampled == pytest.approx(
        np.array(
            [
                [0.0, 0.0],
                [1 / 3, 0.0],
                [2 / 3, 0.0],
                [1.0, 0.0],
                [1.0, 0.4],
                [1.0, 0.8],
                [1.0, 1.2],
                [1.0, 1.6],
                [1.0, 2.0],
            ]
        )
    )
    # The same curve: the corner is a waypoint, and the length is unchanged.
    assert resampled[3].tolist() == [1.0, 0.0]
    assert path_length(resampled) == pytest.approx(path_length(PATH))


def test_path_with_as_many_waypoints_is_returned_as_it_is() -> None:
    assert resample_path(PATH, 3).tolist() == PATH.tolist()


def test_equal_segments_get_the_odd_waypoint_in_their_order() -> None:
    # One new waypoint for two segments of the same length: the earlier one gets it.
    corner = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])

    assert resample_path(corner, 4).tolist() == [[0.0, 0.0], [0.5, 0.0], [1.0, 0.0], [1.0, 1.0]]


def test_new_waypoints_are_shared_out_by_length_the_largest_remainder_first() -> None:
    # Lengths 1, 2 and 1: three new waypoints are shares of 0.75, 1.5 and 0.75. The middle
    # segment gets one, and the two left over go to the equal remainders in their order.
    path = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 2.0], [2.0, 2.0]])

    resampled = resample_path(path, 7)

    assert resampled == pytest.approx(
        np.array(
            [[0.0, 0.0], [0.5, 0.0], [1.0, 0.0], [1.0, 1.0], [1.0, 2.0], [1.5, 2.0], [2.0, 2.0]]
        )
    )


@pytest.mark.parametrize("count", [4, 5, 16, 37])
def test_resampled_path_is_the_same_curve_for_any_count(count: int) -> None:
    rng = np.random.default_rng(count)
    path = rng.uniform(-1.0, 1.0, size=(4, 3))

    resampled = resample_path(path, count)

    assert len(resampled) == count
    assert path_length(resampled) == pytest.approx(path_length(path))
    # Every waypoint of the path occurs, in its order.
    rows = [int(np.flatnonzero((resampled == point).all(axis=1))[0]) for point in path]
    assert rows == sorted(rows)
    assert (rows[0], rows[-1]) == (0, count - 1)
    # The spacing is as even as the corners allow: no step is longer than what the
    # longest segment gets.
    steps = np.linalg.norm(np.diff(resampled, axis=0), axis=1)
    assert steps.max() <= np.linalg.norm(np.diff(path, axis=0), axis=1).max() + 1e-12


def test_repeated_waypoints_and_paths_without_length() -> None:
    repeated = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 2.0]])

    # Both copies of the repeated waypoint stay; the two new ones go to the segments that
    # have a length, one each.
    assert resample_path(repeated, 6) == pytest.approx(
        np.array([[0.0, 0.0], [0.5, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])
    )
    assert resample_path(PATH[:1], 3).tolist() == [[0.0, 0.0]] * 3
    assert resample_path(np.array([[0.5, 0.5], [0.5, 0.5]]), 4).tolist() == [[0.5, 0.5]] * 4


@pytest.mark.parametrize(
    ("path", "count", "message"),
    [
        (np.zeros(3), 4, "expected a path of shape"),
        (np.zeros((0, 3)), 4, "expected a path of shape"),
        (np.array([[0.0, np.inf]]), 4, "not finite"),
        (PATH, 2, "the path has 3 waypoints, which cannot be kept in 2"),
    ],
)
def test_invalid_input_is_rejected(path: np.ndarray, count: int, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        resample_path(path, count)


def test_fraction_deviation_is_zero_for_equally_spaced_waypoints() -> None:
    equal = np.linspace([0.0, 0.0], [3.0, 4.0], 7)

    assert fraction_deviation(equal) == pytest.approx(np.zeros(7), abs=1e-12)
    # A path without length, or with one waypoint, has nothing to deviate.
    assert fraction_deviation(np.array([[0.5, 0.5]] * 3)).tolist() == [0.0, 0.0, 0.0]
    assert fraction_deviation(PATH[:1]).tolist() == [0.0]


def test_fraction_deviation_measures_the_distance_from_equal_spacing() -> None:
    # Lengths 1 and 2: the corner lies at a third of the path, where the second of three
    # equally spaced waypoints would lie at a half.
    assert fraction_deviation(PATH) == pytest.approx([0.0, 1 / 2 - 1 / 3, 0.0])
    # The 9 waypoints of the resampled path: two new ones on the short segment and four
    # on the long one. Waypoint 3 is the corner, at 1/3 instead of 3/8.
    deviation = fraction_deviation(resample_path(PATH, 9))
    assert deviation[3] == pytest.approx(3 / 8 - 1 / 3)
    assert deviation.max() == pytest.approx(3 / 8 - 1 / 3)
    assert (deviation[0], deviation[-1]) == (0.0, 0.0)


@pytest.mark.parametrize(
    ("path", "message"),
    [(np.zeros(3), "expected a path of shape"), (np.array([[0.0, np.nan]]), "not finite")],
)
def test_fraction_deviation_rejects_invalid_paths(path: np.ndarray, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        fraction_deviation(path)
