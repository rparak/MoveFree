"""Collision checker on the UR5e against fixed scenes with known outcomes.

Uses the shipped robot and collision configs and the downloaded UR5e model.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pytest

from movefree.collision import CollisionChecker, ConfigCheck
from movefree.config import CollisionConfig, RobotConfig, load_config
from movefree.robots import RobotModel
from movefree.scenes import OBSTACLE_GEOM_PREFIX, Obstacle, build_scene_model

FIXTURE_FILE = Path(__file__).resolve().parents[1] / "fixtures" / "ur5e_collision_cases.yaml"
DISTANCE_TOLERANCE = 1e-6


@dataclass(frozen=True)
class ConfigurationCase:
    name: str
    reason: str
    obstacles: tuple[Obstacle, ...]
    q: tuple[float, ...]
    free: bool
    blocked_by: Literal["floor", "self", "obstacle", "limits"] | None = None
    min_distance: float | None = None
    obstacle_clearance: float | None = None


@dataclass(frozen=True)
class SegmentCase:
    name: str
    reason: str
    obstacles: tuple[Obstacle, ...]
    q_from: tuple[float, ...]
    q_to: tuple[float, ...]
    free: bool


@dataclass(frozen=True)
class CollisionCases:
    configurations: tuple[ConfigurationCase, ...]
    segments: tuple[SegmentCase, ...]


CASES = load_config(FIXTURE_FILE, CollisionCases)


def make_checker(
    ur5e: RobotConfig, collision_config: CollisionConfig, root: Path, obstacles: tuple
) -> CollisionChecker:
    model = build_scene_model(ur5e, obstacles, root)
    return CollisionChecker(model, RobotModel.from_model(model, ur5e), collision_config)


def cause(check: ConfigCheck) -> str:
    """Names what blocks a configuration, from its closest pair."""
    if not check.in_limits:
        return "limits"
    assert check.closest_pair is not None
    if "floor" in check.closest_pair:
        return "floor"
    if any(name.startswith(OBSTACLE_GEOM_PREFIX) for name in check.closest_pair):
        return "obstacle"
    return "self"


def test_fixture_file_covers_free_and_blocked_cases_of_every_kind() -> None:
    assert {case.blocked_by for case in CASES.configurations} == {
        None,
        "floor",
        "self",
        "obstacle",
        "limits",
    }
    assert {case.free for case in CASES.segments} == {True, False}
    assert all(case.blocked_by is None for case in CASES.configurations if case.free)
    assert all(case.blocked_by is not None for case in CASES.configurations if not case.free)


@pytest.mark.parametrize("case", CASES.configurations, ids=lambda case: case.name)
def test_configuration_has_its_known_outcome(
    case: ConfigurationCase, ur5e: RobotConfig, collision_config: CollisionConfig, repo_root: Path
) -> None:
    checker = make_checker(ur5e, collision_config, repo_root, case.obstacles)
    q = np.array(case.q)

    check = checker.check_config(q)

    assert check.free is case.free, case.reason
    assert checker.is_free(q) is case.free, case.reason
    if case.blocked_by is not None:
        assert cause(check) == case.blocked_by, case.reason
    if case.min_distance is not None:
        assert check.min_distance == pytest.approx(case.min_distance, abs=DISTANCE_TOLERANCE)
    if case.obstacle_clearance is not None:
        assert check.obstacle_clearance == pytest.approx(
            case.obstacle_clearance, abs=DISTANCE_TOLERANCE
        )


@pytest.mark.parametrize("case", CASES.segments, ids=lambda case: case.name)
def test_segment_has_its_known_outcome(
    case: SegmentCase, ur5e: RobotConfig, collision_config: CollisionConfig, repo_root: Path
) -> None:
    checker = make_checker(ur5e, collision_config, repo_root, case.obstacles)
    q_from, q_to = np.array(case.q_from), np.array(case.q_to)

    # The ends are free in every case; only the motion between them differs.
    assert checker.is_free(q_from)
    assert checker.is_free(q_to)
    assert checker.is_segment_free(q_from, q_to) is case.free, case.reason
    assert checker.is_segment_free(q_to, q_from) is case.free, case.reason
    check = checker.check_segment(q_from, q_to)
    assert check.free is case.free
    assert (check.blocked_at is None) is case.free
