"""Shared fixtures for the MoveFree test suite."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import mujoco
import numpy as np
import pytest

from movefree.config import CollisionConfig, RobotConfig, from_dict, load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES_ROOT = REPO_ROOT / "tests" / "fixtures"
# Set by GitHub Actions; there the robot model must be present, so a skip would hide a failure.
CI_ENV_VAR = "CI"
# Set by a CI job that renders offscreen (to osmesa on Linux); there a rendering test
# must run, so a missing graphics context fails it instead of skipping it.
RENDERING_ENV_VAR = "MUJOCO_GL"


def arm3_robot_data() -> dict:
    """Robot config of the analytic test arm in ``tests/fixtures/arm3`` as plain data."""
    joint_defaults = {"velocity_max": 2.0, "acceleration_max": 4.0}
    return {
        "name": "arm3",
        "mjcf_path": "arm3/arm3.xml",
        "model_source": {
            "repository": "movefree/tests",
            "commit": "0" * 40,
            "directory": "arm3",
        },
        "base_body": "base",
        "mount_bodies": [],
        "collision": {"cylinders_as_capsules": False},
        # joint_1 turns link_1 about the vertical axis; cells of about 1 degree.
        "reachability": {"joint_count": 1, "max_cell_size": 0.02},
        "end_effector_site": "tcp",
        "joints": [
            {
                "name": "joint_1",
                "position_min": -3.0,
                "position_max": 3.0,
                "start_goal_min": -3.0,
                "start_goal_max": 3.0,
                **joint_defaults,
            },
            {
                "name": "joint_2",
                "position_min": -2.5,
                "position_max": 2.5,
                "start_goal_min": -1.5,
                "start_goal_max": 1.0,
                **joint_defaults,
            },
            {
                "name": "joint_3",
                "position_min": -3.0,
                "position_max": 3.0,
                "start_goal_min": -2.0,
                "start_goal_max": 2.0,
                **joint_defaults,
            },
        ],
    }


def arm3_scene_data() -> dict:
    """A scene config for the test arm as plain data: small plates on the direct path.

    The reachability test of the generator is off; tests switch it on where they need it.
    """
    return {
        "obstacle": {
            "thickness": [{"min": 0.02, "max": 0.08}],
            "width": [{"min": 0.1, "max": 0.3}],
            "height": [{"min": 0.1, "max": 0.3}],
            "yaw": [{"min": -0.5, "max": 0.5}],
            "path_fraction": [{"min": 0.5, "max": 0.5}],
            "max_center_offset": 0.5,
        },
        "endpoint_clearance": 0.02,
        "reject_unreachable_goal": False,
        "max_pair_attempts": 200,
        "max_size_attempts": 5,
    }


def render_data() -> dict:
    """A small render config as plain data: quick to draw, with the shipped look."""
    return {
        "image": {
            "width": 160,
            "height": 120,
            "antialiasing_samples": 0,
            "supersampling": 1,
            "shadow_map_size": 512,
        },
        "camera": {
            "auto_frame": False,
            "margin": 1.1,
            "lookat": [0.0, 0.0, 0.35],
            "distance": 2.2,
            "azimuth": 2.35,
            "elevation": -0.38,
            "field_of_view": 0.785,
        },
        "lighting": {
            "ambient": 0.3,
            "fill": 0.22,
            "key": 0.65,
            "key_specular": 0.2,
            "key_position": [0.6, -0.6, 3.2],
            "key_target": [0.0, 0.0, 0.2],
            "key_cutoff": 0.87,
            "key_exponent": 6.0,
            "shadow_cone": 0.5,
        },
        "palette": {
            "background": "#0b0f17",
            "floor": "#55667a",
            "floor_alternate": "#4a5a6d",
            "obstacle": "#e0766b",
            "obstacle_opacity": 1.0,
            "obstacle_edge": "#f3aaa1",
            "ghost": "#dbe6f5",
            "ghost_opacity": 0.34,
            "methods": {"rrt_connect": "#257de0", "il": "#f47230", "il_hybrid": "#00b894"},
            "marks": "#e6e9ef",
            "raw_path": "#8a96a8",
            "passages": {
                "left": "#338ced",
                "right": "#e76624",
                "over": "#00a888",
                "under": "#d28e05",
            },
        },
        "floor": {"tile_size": 0.5, "haze": 0.8, "view_distance": 14.0},
        "overlay": {
            "color_path_by_class": False,
            "emission": 0.3,
            "path_radius": 0.006,
            "raw_path_radius": 0.0025,
            "start_ring_radius": 0.06,
            "goal_marker_radius": 0.026,
            "obstacle_edge_radius": 0.0035,
        },
        "playback": {"joint_speed": 2.0, "frames_per_second": 10, "hold_time": 0.2},
    }


def point_box_distance(point: np.ndarray, half_extents: np.ndarray) -> float:
    """Distance from a point to an axis-aligned box centered at the origin."""
    return float(np.linalg.norm(np.maximum(np.abs(point) - half_extents, 0.0)))


def segment_box_distance(start: np.ndarray, end: np.ndarray, half_extents: np.ndarray) -> float:
    """Distance from a segment to an axis-aligned box centered at the origin.

    Independent of MuJoCo and of ``movefree.collision``: the distance from a point to a
    convex set is convex along a line, so a ternary search finds its minimum. The smallest
    value of all probes is returned, so that a segment with a stretch inside the box gives
    exactly zero even when the search ends at the edge of that stretch.
    """

    def distance_at(parameter: float) -> float:
        return point_box_distance(start + parameter * (end - start), half_extents)

    low, high = 0.0, 1.0
    best = min(distance_at(low), distance_at(high))
    for _ in range(100):
        first = low + (high - low) / 3.0
        second = high - (high - low) / 3.0
        at_first, at_second = distance_at(first), distance_at(second)
        best = min(best, at_first, at_second)
        if at_first <= at_second:
            high = second
        else:
            low = first
    return best


def segment_segment_distance(
    start_a: np.ndarray, end_a: np.ndarray, start_b: np.ndarray, end_b: np.ndarray
) -> float:
    """Distance between two segments, by the closest points of the two lines with clamping."""
    along_a, along_b, offset = end_a - start_a, end_b - start_b, start_a - start_b
    length_a, length_b = float(along_a @ along_a), float(along_b @ along_b)
    projection_b = float(along_b @ offset)
    if length_a == 0.0 and length_b == 0.0:
        return float(np.linalg.norm(offset))
    if length_a == 0.0:
        on_a, on_b = 0.0, float(np.clip(projection_b / length_b, 0.0, 1.0))
    else:
        projection_a = float(along_a @ offset)
        if length_b == 0.0:
            on_a, on_b = float(np.clip(-projection_a / length_a, 0.0, 1.0)), 0.0
        else:
            mixed = float(along_a @ along_b)
            denominator = length_a * length_b - mixed * mixed
            on_a = 0.0
            if denominator > 0.0:
                on_a = (mixed * projection_b - projection_a * length_b) / denominator
                on_a = float(np.clip(on_a, 0.0, 1.0))
            on_b = (mixed * on_a + projection_b) / length_b
            if on_b < 0.0:
                on_a, on_b = float(np.clip(-projection_a / length_a, 0.0, 1.0)), 0.0
            elif on_b > 1.0:
                on_a = float(np.clip((mixed - projection_a) / length_a, 0.0, 1.0))
                on_b = 1.0
    return float(np.linalg.norm(start_a + on_a * along_a - start_b - on_b * along_b))


@dataclass(frozen=True)
class IndependentDistances:
    """Smallest signed distances of a robot made of capsules, by independent geometry [m]."""

    obstacles: float
    floor: float
    self_collision: float
    axis_crossings: int
    """Number of capsule and box pairs in which the capsule axis passes through the box."""

    @property
    def smallest(self) -> float:
        """Smallest of the three distances."""
        return min(self.obstacles, self.floor, self.self_collision)


def independent_distances(
    model: mujoco.MjModel, q: np.ndarray, mount_bodies: Sequence[str]
) -> IndependentDistances:
    """Measures a configuration without ``mj_geomDistance`` and without ``movefree.collision``.

    Covers capsules on the robot, boxes as obstacles and the floor plane z = 0. MuJoCo is
    used for the forward kinematics only. The pair rules are restated here: every capsule
    against every box; every capsule that is not on a mount body against the floor;
    capsules of different bodies that are not parent and child against each other.
    """
    data = mujoco.MjData(model)
    data.qpos[:] = q
    mujoco.mj_kinematics(model, data)
    capsules = [
        geom
        for geom in range(model.ngeom)
        if model.geom_bodyid[geom] != 0 and model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_CAPSULE
    ]
    boxes = [
        geom
        for geom in range(model.ngeom)
        if model.geom_bodyid[geom] == 0 and model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_BOX
    ]
    ends, radii, bodies = {}, {}, {}
    for capsule in capsules:
        radii[capsule], half_length = model.geom_size[capsule][:2]
        axis = data.geom_xmat[capsule].reshape(3, 3)[:, 2]
        center = data.geom_xpos[capsule]
        ends[capsule] = (center - half_length * axis, center + half_length * axis)
        bodies[capsule] = int(model.geom_bodyid[capsule])

    obstacles = floor = self_collision = float("inf")
    axis_crossings = 0
    for capsule in capsules:
        for box in boxes:
            rotation = data.geom_xmat[box].reshape(3, 3)
            start, end = (rotation.T @ (point - data.geom_xpos[box]) for point in ends[capsule])
            axis_distance = segment_box_distance(start, end, model.geom_size[box])
            axis_crossings += axis_distance == 0.0
            # An axis inside the box counts as minus the radius.
            obstacles = min(obstacles, axis_distance - radii[capsule])
        if model.body(bodies[capsule]).name not in mount_bodies:
            lowest = min(ends[capsule][0][2], ends[capsule][1][2])
            floor = min(floor, float(lowest) - radii[capsule])
    for index, first in enumerate(capsules):
        for second in capsules[index + 1 :]:
            parent_first = int(model.body_parentid[bodies[first]])
            parent_second = int(model.body_parentid[bodies[second]])
            if bodies[first] in (bodies[second], parent_second) or parent_first == bodies[second]:
                continue
            distance = segment_segment_distance(*ends[first], *ends[second])
            self_collision = min(self_collision, distance - radii[first] - radii[second])
    return IndependentDistances(
        obstacles=obstacles,
        floor=floor,
        self_collision=self_collision,
        axis_crossings=axis_crossings,
    )


def independent_capsule_obstacle_clearance(model: mujoco.MjModel, q: np.ndarray) -> float:
    """Smallest distance between the robot capsules and the box obstacles of a scene model.

    Independent of ``mj_geomDistance`` and ``movefree.collision``; a capsule whose axis
    passes through a box counts as minus its radius. Infinity without capsules or boxes.
    """
    return independent_distances(model, q, ()).obstacles


@pytest.fixture(scope="session")
def capsule_obstacle_clearance() -> Callable[[mujoco.MjModel, np.ndarray], float]:
    """Independent robot-to-obstacle clearance for robots whose links are capsules."""
    return independent_capsule_obstacle_clearance


@pytest.fixture(scope="session")
def oracle() -> Callable[[mujoco.MjModel, np.ndarray, Sequence[str]], IndependentDistances]:
    """Independent distances of a capsule robot to obstacles, floor and itself."""
    return independent_distances


@pytest.fixture(scope="session")
def segment_distance() -> Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], float]:
    """Independent distance between two segments."""
    return segment_segment_distance


@pytest.fixture(scope="session")
def box_distance() -> Callable[[np.ndarray, np.ndarray, np.ndarray], float]:
    """Independent distance from a segment to an axis-aligned box at the origin."""
    return segment_box_distance


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """Root directory of the repository."""
    return REPO_ROOT


@pytest.fixture(scope="session")
def fixtures_root() -> Path:
    """Directory of the test fixtures; the root of the test arm's MJCF path."""
    return FIXTURES_ROOT


@pytest.fixture(scope="session")
def arm3_data() -> Callable[[], dict]:
    """Returns a function that gives a fresh, editable copy of the test arm config data."""
    return arm3_robot_data


@pytest.fixture(scope="session")
def arm3_scenes() -> Callable[[], dict]:
    """Returns a function that gives a fresh, editable copy of the test arm's scene config."""
    return arm3_scene_data


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Marks every test that renders offscreen with ``render``.

    The marker follows from the fixture, so that no rendering test can miss it:
    ``pytest -m "not render"`` leaves out exactly the tests that need a graphics
    context.
    """
    for item in items:
        if "offscreen_rendering" in getattr(item, "fixturenames", ()):
            item.add_marker(pytest.mark.render)


@pytest.fixture(scope="session")
def offscreen_rendering() -> None:
    """Skips a test on a machine that cannot render offscreen.

    Asked in another process, because MuJoCo can end the process instead of raising
    when no graphics context can be made (a Linux machine without EGL or OSMesa).
    """
    probe = (
        "import mujoco; mujoco.Renderer(mujoco.MjModel.from_xml_string('<mujoco/>'), 8, 8).render()"
    )
    result = subprocess.run([sys.executable, "-c", probe], capture_output=True, check=False)
    if result.returncode != 0:
        message = "no graphics context for offscreen rendering on this machine"
        if os.environ.get(CI_ENV_VAR) and os.environ.get(RENDERING_ENV_VAR):
            stderr = result.stderr.decode(errors="replace").strip()
            pytest.fail(f"{message}, although {RENDERING_ENV_VAR} is set in CI: {stderr}")
        pytest.skip(message)


@pytest.fixture(scope="session")
def render_config_data() -> Callable[[], dict]:
    """Returns a function that gives a fresh, editable copy of a small render config."""
    return render_data


@pytest.fixture(scope="session")
def arm3() -> RobotConfig:
    """Robot config of the analytic three-link test arm."""
    return from_dict(RobotConfig, arm3_robot_data())


ARM3_OFFSET_BASE = (3.0, -2.0, 0.5)
"""Where ``arm3_offset_root`` puts the base of the test arm: several arm lengths from the origin."""


@pytest.fixture(scope="session")
def arm3_offset_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A root directory with the test arm on a base that is not at the world origin.

    The robots of the project stand at the origin, where a forgotten base offset
    changes nothing. The arm reaches 1 m, so an obstacle that is placed without the
    offset is out of its reach. Use it as ``root`` with the ``arm3`` robot config.
    """
    root = tmp_path_factory.mktemp("arm3_offset")
    mjcf = (FIXTURES_ROOT / "arm3" / "arm3.xml").read_text(encoding="utf-8")
    base = '<body name="base">'
    if mjcf.count(base) != 1:
        raise RuntimeError("the base body of tests/fixtures/arm3/arm3.xml was not found")
    position = " ".join(str(value) for value in ARM3_OFFSET_BASE)
    (root / "arm3").mkdir()
    (root / "arm3" / "arm3.xml").write_text(
        mjcf.replace(base, f'<body name="base" pos="{position}">'), encoding="utf-8"
    )
    return root


@pytest.fixture(scope="session")
def ur5e(repo_root: Path) -> RobotConfig:
    """The shipped UR5e robot config; needs the downloaded model.

    Without the model the test is skipped locally and fails in CI.
    """
    robot = load_config(repo_root / "configs" / "robots" / "ur5e.yaml", RobotConfig)
    if not (repo_root / robot.mjcf_path).is_file():
        message = f"{robot.mjcf_path} is missing; run `python scripts/fetch_models.py`"
        if os.environ.get(CI_ENV_VAR):
            pytest.fail(message)
        pytest.skip(message)
    return robot


@pytest.fixture(scope="session")
def collision_config(repo_root: Path) -> CollisionConfig:
    """The shipped collision checker config."""
    return load_config(repo_root / "configs" / "collision" / "checker.yaml", CollisionConfig)


@pytest.fixture(scope="session")
def load_script() -> Callable[[str], ModuleType]:
    """Returns a function that imports a file from ``scripts/`` as a module."""
    loaded: dict[str, ModuleType] = {}

    def _load(name: str) -> ModuleType:
        if name not in loaded:
            module_name = f"movefree_scripts.{name}"
            spec = importlib.util.spec_from_file_location(
                module_name, REPO_ROOT / "scripts" / f"{name}.py"
            )
            assert spec is not None and spec.loader is not None
            module = importlib.util.module_from_spec(spec)
            # Dataclasses resolve their annotations through sys.modules.
            sys.modules[module_name] = module
            spec.loader.exec_module(module)
            loaded[name] = module
        return loaded[name]

    return _load
