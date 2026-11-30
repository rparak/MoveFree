"""Tests of the scene composition for rendering, on the analytic test arm.

Nothing here draws: a scene of geoms is put together and inspected, which needs
no graphics context. Drawing is tested in tests/integration/test_replay.py.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path

import mujoco
import numpy as np
import pytest

from movefree.bench.homotopy import Passage
from movefree.config import RenderConfig, RobotConfig, from_dict, hex_to_rgb
from movefree.scenes import FLOOR_GEOM_NAME, Obstacle, Scene, obstacle_geom_name
from movefree.viz import (
    PathOverlay,
    SceneRenderer,
    build_visual_model,
    passage_color,
    planned_path_overlay,
    raw_path_overlay,
    shaded,
)

BOX = Obstacle(position=(0.8, 0.0, 0.5), size=(0.01, 0.2, 0.2), yaw=math.pi / 2)
SCENE = Scene(q_start=(-0.5, 0.0, 0.0), q_goal=(0.5, 0.2, 0.0), obstacles=(BOX,))
# The test arm has three capsules, all on bodies that move.
ARM_GEOMS = 3
MAX_GEOMS = 200


@pytest.fixture(scope="module")
def render(render_config_data: Callable[[], dict]) -> RenderConfig:
    return from_dict(RenderConfig, render_config_data())


@pytest.fixture
def renderer(arm3: RobotConfig, render: RenderConfig, fixtures_root: Path) -> SceneRenderer:
    return SceneRenderer(arm3, SCENE, render, fixtures_root)


def scene_of(renderer: SceneRenderer, max_geoms: int = MAX_GEOMS) -> mujoco.MjvScene:
    """The scene of the model as MuJoCo fills it, before anything is appended."""
    scene = mujoco.MjvScene(renderer.model, maxgeom=max_geoms)
    mujoco.mjv_updateScene(
        renderer.model,
        renderer.data,
        renderer.option,
        None,
        renderer.camera(),
        mujoco.mjtCatBit.mjCAT_ALL,
        scene,
    )
    return scene


def test_visual_model_has_the_look_of_the_render_config(
    arm3: RobotConfig, render: RenderConfig, fixtures_root: Path
) -> None:
    model = build_visual_model(arm3, SCENE.obstacles, fixtures_root, render)

    assert (model.vis.global_.offwidth, model.vis.global_.offheight) == (160, 120)
    assert model.vis.global_.fovy == pytest.approx(math.degrees(0.785))
    assert model.vis.quality.offsamples == 0
    assert model.vis.quality.shadowsize == 512
    assert model.vis.headlight.ambient.tolist() == pytest.approx([0.45] * 3)
    assert model.vis.headlight.diffuse.tolist() == pytest.approx([0.35] * 3)
    assert model.vis.rgba.haze.tolist() == pytest.approx([1.0, 1.0, 1.0, 1.0])
    # The box in the colour of the palette, see-through.
    box = model.geom(obstacle_geom_name(0))
    assert model.mat_rgba[box.matid[0]].tolist() == pytest.approx(
        [*hex_to_rgb("#454d5c"), 0.8], abs=1e-6
    )
    # The floor has the grid: one cell of the texture, 64 pixels wide, per 0.25 m.
    floor = model.geom(FLOOR_GEOM_NAME)
    assert model.mat_texrepeat[floor.matid[0]].tolist() == pytest.approx([8.0, 8.0])
    grid = model.mat_texid[floor.matid[0]][mujoco.mjtTextureRole.mjTEXROLE_RGB]
    assert (model.tex_width[grid], model.tex_height[grid]) == (64, 64)
    assert model.mat_texuniform[floor.matid[0]]
    # One directional light that casts shadows, shining down along the configured direction
    # from behind the point the camera looks at.
    assert model.nlight == 1
    assert model.light_castshadow[0]
    assert model.light_type[0] == mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    direction = np.array([-0.4, 0.4, -1.0]) / np.linalg.norm([-0.4, 0.4, -1.0])
    assert model.light_dir[0] == pytest.approx(direction)
    assert model.light_pos[0] == pytest.approx(np.array([0.0, 0.0, 0.35]) - 2.2 * direction)
    # The geometry is that of the scene model.
    assert box.pos.tolist() == pytest.approx(list(BOX.position))
    assert box.size.tolist() == pytest.approx([0.005, 0.1, 0.1])


def test_camera_is_the_one_of_the_render_config(renderer: SceneRenderer) -> None:
    camera = renderer.camera()

    assert camera.type == mujoco.mjtCamera.mjCAMERA_FREE
    assert camera.lookat.tolist() == pytest.approx([0.0, 0.0, 0.35])
    assert camera.distance == pytest.approx(2.2)
    # MuJoCo takes degrees.
    assert camera.azimuth == pytest.approx(math.degrees(2.35))
    assert camera.elevation == pytest.approx(math.degrees(-0.38))


def test_robot_is_drawn_at_the_start_until_it_is_moved(renderer: SceneRenderer) -> None:
    tool = renderer.data.site("tcp").xpos.copy()
    # joint_1 = -0.5 turns the stretched arm of length 1 about the vertical axis.
    assert tool == pytest.approx([math.cos(-0.5), math.sin(-0.5), 0.5])

    renderer.set_configuration(np.array([0.5, 0.0, 0.0]))

    assert renderer.data.site("tcp").xpos == pytest.approx([math.cos(0.5), math.sin(0.5), 0.5])


def test_sites_are_not_drawn(renderer: SceneRenderer) -> None:
    scene = scene_of(renderer)

    kinds = {scene.geoms[index].objtype for index in range(scene.ngeom)}
    assert mujoco.mjtObj.mjOBJ_SITE not in kinds
    assert mujoco.mjtObj.mjOBJ_GEOM in kinds


def test_ghost_is_the_robot_at_another_configuration_in_one_tint(
    renderer: SceneRenderer,
) -> None:
    scene = scene_of(renderer)
    before = scene.ngeom
    drawn = {
        scene.geoms[index].objid: scene.geoms[index].pos.copy()
        for index in range(before)
        if scene.geoms[index].objtype == mujoco.mjtObj.mjOBJ_GEOM
    }

    untouched = [
        (
            scene.geoms[index].rgba.copy(),
            scene.geoms[index].matid,
            scene.geoms[index].category,
            scene.geoms[index].castshadow,
        )
        for index in range(before)
    ]

    renderer.decorate(scene, ghost=np.array(SCENE.q_goal))

    assert scene.ngeom == before + ARM_GEOMS
    # What was in the scene keeps its look: only the added geoms are tinted.
    for index, (rgba, matid, category, castshadow) in enumerate(untouched):
        geom = scene.geoms[index]
        assert geom.rgba.tolist() == rgba.tolist()
        assert (geom.matid, geom.category, geom.castshadow) == (matid, category, castshadow)
    assert any(scene.geoms[index].castshadow for index in range(before))
    tint = [*hex_to_rgb("#8594a8"), 0.35]
    link_3 = renderer.model.geom("link_3_geom").id
    for index in range(before, scene.ngeom):
        geom = scene.geoms[index]
        assert geom.rgba.tolist() == pytest.approx(tint, abs=1e-6)
        assert geom.castshadow == 0
        assert geom.transparent == 1
        assert geom.matid == -1
        assert geom.category == mujoco.mjtCatBit.mjCAT_DECOR
        # Neither the floor nor the box is drawn a second time.
        assert renderer.model.geom_bodyid[geom.objid] != 0
        if geom.objid == link_3:
            # At the goal, not where the robot itself is drawn.
            assert np.linalg.norm(geom.pos - drawn[link_3]) > 0.5
    # The robot that is drawn stays at the start.
    assert renderer.data.site("tcp").xpos == pytest.approx([math.cos(-0.5), math.sin(-0.5), 0.5])


def test_path_is_a_line_of_capsules_with_a_marker_per_waypoint(
    renderer: SceneRenderer, render: RenderConfig
) -> None:
    line = np.array([[0.0, 0.0, 1.0], [0.1, 0.0, 1.0], [0.1, 0.2, 1.0], [0.1, 0.2, 1.5]])
    waypoints = line[[0, 3]]
    scene = scene_of(renderer)
    before = scene.ngeom

    renderer.decorate(scene, overlays=[planned_path_overlay(render, line, waypoints, Passage.OVER)])

    added = [scene.geoms[index] for index in range(before, scene.ngeom)]
    assert [geom.type for geom in added] == [mujoco.mjtGeom.mjGEOM_CAPSULE] * 3 + [
        mujoco.mjtGeom.mjGEOM_SPHERE
    ] * 2
    capsules, markers = added[:3], added[3:]
    # Each capsule lies between two neighbours of the line: centered between them, as long
    # as their distance, with the radius of the config.
    for geom, start, end in zip(capsules, line[:-1], line[1:], strict=True):
        assert geom.pos == pytest.approx((start + end) / 2.0)
        assert geom.size[0] == pytest.approx(0.005)
        assert 2.0 * geom.size[2] == pytest.approx(np.linalg.norm(end - start))
        assert geom.rgba.tolist() == pytest.approx([*hex_to_rgb("#00b894"), 1.0], abs=1e-6)
    for geom, position in zip(markers, waypoints, strict=True):
        assert geom.pos == pytest.approx(position)
        assert geom.size[0] == pytest.approx(0.016)
        # Half as bright as the line (waypoint_shade 0.5).
        assert geom.rgba[:3].tolist() == pytest.approx(
            [channel / 2 for channel in hex_to_rgb("#00b894")], abs=3e-3
        )
    assert all(geom.castshadow == 0 for geom in added)
    assert all(geom.category == mujoco.mjtCatBit.mjCAT_DECOR for geom in added)


def test_dense_positions_are_thinned_to_the_radius_of_the_line(
    renderer: SceneRenderer, render: RenderConfig
) -> None:
    # 1001 positions 1 mm apart, drawn with a radius of 5 mm.
    line = np.column_stack([np.linspace(0.0, 1.0, 1001), np.zeros(1001), np.ones(1001)])
    scene = scene_of(renderer, max_geoms=400)
    before = scene.ngeom

    renderer.decorate(scene, overlays=[planned_path_overlay(render, line, np.empty((0, 3)), None)])

    capsules = [scene.geoms[index] for index in range(before, scene.ngeom)]
    # Neighbours at least one radius apart, up to the rounding of the positions: about
    # 200 capsules instead of 1,000, none shorter than the radius except the last.
    assert 160 <= len(capsules) <= 200
    lengths = sorted(2.0 * geom.size[2] for geom in capsules)
    assert lengths[1] >= 0.005 - 1e-9
    # The line still runs from the first to the last position, without a gap.
    ends = sorted(geom.pos[0] - geom.size[2] for geom in capsules)
    assert ends[0] == pytest.approx(0.0)
    assert sum(2.0 * geom.size[2] for geom in capsules) == pytest.approx(1.0)
    # Without a label the path has the neutral colour.
    assert capsules[0].rgba.tolist() == pytest.approx([*hex_to_rgb("#5f6368"), 1.0], abs=1e-6)


def test_raw_path_is_a_thin_neutral_line_without_markers(
    renderer: SceneRenderer, render: RenderConfig
) -> None:
    line = np.array([[0.0, 0.0, 1.0], [0.5, 0.0, 1.0]])
    scene = scene_of(renderer)
    before = scene.ngeom

    renderer.decorate(scene, overlays=[raw_path_overlay(render, line)])

    assert scene.ngeom == before + 1
    assert scene.geoms[before].size[0] == pytest.approx(0.0025)
    assert scene.geoms[before].rgba.tolist() == pytest.approx(
        [*hex_to_rgb("#9aa0a6"), 1.0], abs=1e-6
    )


@pytest.mark.parametrize(
    "line",
    [
        np.empty((0, 3)),
        np.array([[0.1, 0.2, 0.3]]),
        np.array([[0.1, 0.2, 0.3]] * 4),
    ],
)
def test_positions_without_extent_give_no_line(
    renderer: SceneRenderer, render: RenderConfig, line: np.ndarray
) -> None:
    scene = scene_of(renderer)
    before = scene.ngeom

    renderer.decorate(scene, overlays=[raw_path_overlay(render, line)])

    assert scene.ngeom == before


def test_scene_without_room_is_an_error(renderer: SceneRenderer, render: RenderConfig) -> None:
    line = np.column_stack([np.linspace(0.0, 1.0, 11), np.zeros(11), np.ones(11)])
    scene = scene_of(renderer)
    full = mujoco.MjvScene(renderer.model, maxgeom=scene.ngeom + 5)
    mujoco.mjv_updateScene(
        renderer.model,
        renderer.data,
        renderer.option,
        None,
        renderer.camera(),
        mujoco.mjtCatBit.mjCAT_ALL,
        full,
    )

    with pytest.raises(ValueError, match="no room for a path of 10 geoms"):
        renderer.decorate(full, overlays=[raw_path_overlay(render, line)])
    with pytest.raises(ValueError, match="no room for the ghost"):
        renderer.decorate(mujoco.MjvScene(renderer.model, maxgeom=2), ghost=np.array(SCENE.q_goal))
    with pytest.raises(ValueError, match="expected a configuration of shape"):
        renderer.decorate(scene, ghost=np.zeros(2))


def test_every_label_has_its_colour(render: RenderConfig) -> None:
    assert [passage_color(render, passage) for passage in Passage] == [
        "#257de0",
        "#f47230",
        "#00b894",
        "#f2a600",
    ]
    assert passage_color(render, None) == "#5f6368"


def test_shading_darkens_every_channel() -> None:
    assert shaded("#ff8040", 0.5) == "#804020"
    assert shaded("#ff8040", 1.0) == "#ff8040"
    assert shaded("#ff8040", 0.0) == "#000000"
    with pytest.raises(ValueError, match="factor must lie within"):
        shaded("#ff8040", 1.5)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"tool_positions": np.zeros((4, 2))}, "tool_positions must have the shape"),
        ({"waypoints": np.zeros(3)}, "waypoints must have the shape"),
        ({"tool_positions": np.full((2, 3), np.nan)}, "tool_positions must be finite"),
        ({"color": "blue"}, "expected a colour"),
        ({"radius": 0.0}, "must be positive"),
    ],
)
def test_malformed_overlay_is_rejected(changes: dict, message: str) -> None:
    valid = {
        "tool_positions": np.zeros((2, 3)),
        "waypoints": np.zeros((0, 3)),
        "color": "#000000",
        "radius": 0.005,
        "waypoint_color": "#000000",
        "waypoint_radius": 0.01,
    }

    with pytest.raises(ValueError, match=message):
        PathOverlay(**(valid | changes))
