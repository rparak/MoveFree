"""Tests of the scene composition for rendering, on the analytic test arm.

Nothing here draws: a scene of geoms is put together and inspected, which needs
no graphics context. Drawing is tested in tests/integration/test_replay.py.
"""

from __future__ import annotations

import dataclasses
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
    CameraPose,
    DirectionMarks,
    GhostOverlay,
    PathOverlay,
    SceneRenderer,
    build_visual_model,
    camera_axes,
    class_path_overlay,
    direct_ghost,
    direct_path_overlay,
    path_color,
    planned_path_overlay,
    raw_path_overlay,
)

BOX = Obstacle(position=(0.8, 0.0, 0.5), size=(0.01, 0.2, 0.2), yaw=math.pi / 2)
SCENE = Scene(q_start=(-0.5, 0.0, 0.0), q_goal=(0.5, 0.2, 0.0), obstacles=(BOX,))
# The test arm has three capsules, all on bodies that move.
ARM_GEOMS = 3
MAX_GEOMS = 300
# The direction marks of a path: a ring of 32 pieces, the marker at the goal, the arrow.
RING, MARKS = 32, 34
PATH, WAYPOINT, GHOST = "#8fe3a0", "#55cc85", "#dbe6f5"
# Every decorated scene gets the edges of its one box first: the nine that the camera
# of the render config sees, which looks at three of its faces.
BOX_EDGES = 9


@pytest.fixture(scope="module")
def render(render_config_data: Callable[[], dict]) -> RenderConfig:
    return from_dict(RenderConfig, render_config_data())


@pytest.fixture(scope="module")
def render_by_class(render_config_data: Callable[[], dict]) -> RenderConfig:
    data = render_config_data()
    data["overlay"]["color_path_by_class"] = True
    return from_dict(RenderConfig, data)


@pytest.fixture(scope="module")
def auto_frame(render_config_data: Callable[[], dict]) -> RenderConfig:
    data = render_config_data()
    data["camera"]["auto_frame"] = True
    return from_dict(RenderConfig, data)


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
    # With supersampling the offscreen buffer holds the image before it is averaged down.
    doubled = dataclasses.replace(render, image=dataclasses.replace(render.image, supersampling=2))
    larger = build_visual_model(arm3, SCENE.obstacles, fixtures_root, doubled)
    assert (larger.vis.global_.offwidth, larger.vis.global_.offheight) == (320, 240)
    assert model.vis.global_.fovy == pytest.approx(math.degrees(0.785))
    assert model.vis.quality.offsamples == 0
    assert model.vis.quality.shadowsize == 512
    assert model.vis.headlight.ambient.tolist() == pytest.approx([0.3] * 3)
    assert model.vis.headlight.diffuse.tolist() == pytest.approx([0.22] * 3)
    # The floor fades into the dark background.
    assert model.vis.rgba.haze.tolist() == pytest.approx([*hex_to_rgb("#0b0f17"), 1.0])
    assert model.vis.map.haze == pytest.approx(0.8)
    # The floor is drawn up to 14 m from the camera; MuJoCo takes the distance as a
    # multiple of the extent of the model.
    assert model.vis.map.zfar * model.stat.extent == pytest.approx(14.0, rel=1e-6)
    # Shadows are cast within half of the cone of the spot light.
    assert model.vis.map.shadowscale == pytest.approx(0.5)
    # The box in the coral of the palette, opaque.
    box = model.geom(obstacle_geom_name(0))
    assert model.mat_rgba[box.matid[0]].tolist() == pytest.approx(
        [*hex_to_rgb("#e0766b"), 1.0], abs=1e-6
    )
    # The floor is a checkerboard: one texture holds two tiles of 0.5 m, so it repeats
    # every meter, which a plane does at a repeat of 2. It mirrors nothing.
    floor = model.mat(model.geom(FLOOR_GEOM_NAME).matid[0])
    assert floor.texrepeat.tolist() == pytest.approx([2.0, 2.0])
    assert floor.texuniform[0]
    assert floor.reflectance[0] == 0.0
    assert not np.any(model.mat_reflectance)
    # One spot light that casts shadows, shining from its position at its target.
    assert model.nlight == 1
    assert model.light_castshadow[0]
    assert model.light_type[0] == mujoco.mjtLightType.mjLIGHT_SPOT
    assert model.light_pos[0] == pytest.approx([0.6, -0.6, 3.2])
    toward_target = np.array([-0.6, 0.6, -3.0]) / np.linalg.norm([-0.6, 0.6, -3.0])
    assert model.light_dir[0] == pytest.approx(toward_target)
    # MuJoCo takes the cone in degrees.
    assert model.light_cutoff[0] == pytest.approx(math.degrees(0.87))
    assert model.light_exponent[0] == pytest.approx(6.0)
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


# The box of the scene: 0.01 x 0.2 x 0.2 m, turned by a quarter turn about the vertical
# axis, so its thin side lies along the world y-axis.
BOX_HALF_SIZE = np.array([0.1, 0.005, 0.1])


def edge_middles(scene: mujoco.MjvScene, first: int) -> set[tuple[float, ...]]:
    """Where the edges from a geom on lie on the box: per world axis -1, 0 or 1."""
    return {
        tuple(np.round((scene.geoms[index].pos - np.array(BOX.position)) / BOX_HALF_SIZE, 6))
        for index in range(first, scene.ngeom)
    }


def test_box_gets_a_line_along_every_edge_that_the_camera_sees(renderer: SceneRenderer) -> None:
    scene = scene_of(renderer)
    model_geoms = scene.ngeom

    renderer.decorate(scene)

    edges = [scene.geoms[index] for index in range(model_geoms, scene.ngeom)]
    assert len(edges) == BOX_EDGES
    lengths = sorted(round(2.0 * float(edge.size[2]), 6) for edge in edges)
    assert lengths == [0.01] * 3 + [0.2] * 6
    for edge in edges:
        assert edge.type == mujoco.mjtGeom.mjGEOM_CAPSULE
        assert edge.size[0] == pytest.approx(0.0035)
        assert edge.rgba.tolist() == pytest.approx([*hex_to_rgb("#f3aaa1"), 1.0], abs=1e-6)
        assert edge.castshadow == 0
        # A decoration with a number of its own, by which a picture tells the edges apart.
        assert (edge.objtype, edge.objid) == (mujoco.mjtObj.mjOBJ_UNKNOWN, -2)
    # The camera stands in front of the box on the side of +x and -y, and above it: it
    # sees those two faces and the top. The middle of an edge lies half way along one
    # axis and at an end of the other two; the three edges between two of the faces
    # that are turned away, which meet in the far lower corner, are not drawn.
    middles = edge_middles(scene, model_geoms)
    assert len(middles) == BOX_EDGES
    assert all(sorted(np.abs(middle)) == [0.0, 1.0, 1.0] for middle in middles)
    assert not middles & {(-1.0, 1.0, 0.0), (-1.0, 0.0, -1.0), (0.0, 1.0, -1.0)}


def test_face_of_a_turned_box_is_seen_only_from_its_outer_side(
    arm3: RobotConfig, render: RenderConfig, fixtures_root: Path
) -> None:
    # A box of 0.2 x 0.6 x 0.4 m, turned by 0.4 rad. The camera stands 1 m in front of
    # its face on the side of +thickness, at the height of its middle and 0.2 m along
    # its width from the middle of that face: in front of one face, and beside none,
    # although it is not on the axis of the box.
    yaw = 0.4
    thickness_axis = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    width_axis = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
    center = np.array([0.8, 0.0, 0.5])
    box = Obstacle(position=tuple(center), size=(0.2, 0.6, 0.4), yaw=yaw)
    scene_config = Scene(q_start=SCENE.q_start, q_goal=SCENE.q_goal, obstacles=(box,))
    turned = SceneRenderer(arm3, scene_config, render, fixtures_root)
    eye = center + 1.1 * thickness_axis + 0.2 * width_axis
    camera = turned.camera()
    # Looking back along the thickness axis, level, from that place.
    camera.lookat[:] = eye - thickness_axis
    camera.azimuth, camera.elevation, camera.distance = math.degrees(yaw) + 180.0, 0.0, 1.0
    scene = scene_of(turned)
    model_geoms = scene.ngeom

    turned.decorate(scene, camera=camera)

    # The four edges of that one face: each has its middle 0.1 m along the thickness axis.
    middles = np.array([scene.geoms[index].pos for index in range(model_geoms, scene.ngeom)])
    assert len(middles) == 4
    assert (middles - center) @ thickness_axis == pytest.approx(np.full(4, 0.1))
    # From 0.4 m along the width, beyond the side face at 0.3 m, that face is seen too.
    camera.lookat[:] = center + 0.1 * thickness_axis + 0.4 * width_axis
    beside = scene_of(turned)
    turned.decorate(beside, camera=camera)
    assert beside.ngeom - model_geoms == 7


def test_edges_follow_the_camera_that_the_scene_is_seen_from(renderer: SceneRenderer) -> None:
    scene = scene_of(renderer)
    model_geoms = scene.ngeom
    # Straight in front of the face of the box on the side of +x, at its height.
    camera = renderer.camera()
    camera.lookat[:] = BOX.position
    camera.azimuth, camera.elevation, camera.distance = 180.0, 0.0, 2.0

    renderer.decorate(scene, camera=camera)

    # Only that face is seen: its four edges.
    assert edge_middles(scene, model_geoms) == {
        (1.0, -1.0, 0.0),
        (1.0, 1.0, 0.0),
        (1.0, 0.0, -1.0),
        (1.0, 0.0, 1.0),
    }


def test_ghost_is_the_robot_at_another_configuration_in_one_tint(
    renderer: SceneRenderer,
) -> None:
    scene = scene_of(renderer)
    model_geoms = scene.ngeom
    before = model_geoms + BOX_EDGES
    drawn = {
        scene.geoms[index].objid: scene.geoms[index].pos.copy()
        for index in range(model_geoms)
        if scene.geoms[index].objtype == mujoco.mjtObj.mjOBJ_GEOM
    }

    untouched = [
        (
            scene.geoms[index].rgba.copy(),
            scene.geoms[index].matid,
            scene.geoms[index].category,
            scene.geoms[index].castshadow,
        )
        for index in range(model_geoms)
    ]

    renderer.decorate(scene, ghost=np.array(SCENE.q_goal))

    assert scene.ngeom == before + ARM_GEOMS
    # What was in the scene keeps its look: only the added geoms are tinted.
    for index, (rgba, matid, category, castshadow) in enumerate(untouched):
        geom = scene.geoms[index]
        assert geom.rgba.tolist() == rgba.tolist()
        assert (geom.matid, geom.category, geom.castshadow) == (matid, category, castshadow)
    assert any(scene.geoms[index].castshadow for index in range(model_geoms))
    tint = [*hex_to_rgb(GHOST), 0.34]
    link_3 = renderer.model.geom("link_3_geom").id
    for index in range(before, scene.ngeom):
        geom = scene.geoms[index]
        assert geom.rgba.tolist() == pytest.approx(tint, abs=1e-6)
        assert geom.castshadow == 0
        assert geom.transparent == 1
        assert geom.matid == -1
        assert geom.category == mujoco.mjtCatBit.mjCAT_DECOR
        # No object of the model, by which a picture tells a ghost from the robot; the
        # number of its geom stays.
        assert geom.objtype == mujoco.mjtObj.mjOBJ_UNKNOWN
        # Neither the floor nor the box is drawn a second time.
        assert renderer.model.geom_bodyid[geom.objid] != 0
        if geom.objid == link_3:
            # At the goal, not where the robot itself is drawn.
            assert np.linalg.norm(geom.pos - drawn[link_3]) > 0.5
    # The robot that is drawn stays at the start.
    assert renderer.data.site("tcp").xpos == pytest.approx([math.cos(-0.5), math.sin(-0.5), 0.5])


def test_more_ghosts_are_drawn_each_in_its_own_tint(
    renderer: SceneRenderer, render: RenderConfig
) -> None:
    scene = scene_of(renderer)
    before = scene.ngeom + BOX_EDGES
    half_way = np.array([0.0, 0.1, 0.0])

    renderer.decorate(
        scene, ghost=np.array(SCENE.q_goal), more_ghosts=[direct_ghost(render, half_way)]
    )

    # The ghost at the goal first, then the other one: the arm once more.
    assert scene.ngeom == before + 2 * ARM_GEOMS
    link_3 = renderer.model.geom("link_3_geom").id
    positions = []
    for first, tint in ((before, [*hex_to_rgb(GHOST), 0.34]), (before + ARM_GEOMS, None)):
        for index in range(first, first + ARM_GEOMS):
            geom = scene.geoms[index]
            # The muted yellow of the direct motion, fainter than the ghost at the goal.
            expected = tint or [*hex_to_rgb("#e6c86e"), 0.22]
            assert geom.rgba.tolist() == pytest.approx(expected, abs=1e-6)
            assert geom.transparent == 1 and geom.castshadow == 0
            if geom.objid == link_3:
                positions.append(geom.pos.copy())
    # Two robots at two configurations.
    assert np.linalg.norm(positions[0] - positions[1]) > 0.2
    with pytest.raises(ValueError, match="opacity must lie within"):
        GhostOverlay(configuration=half_way, color="#ffffff", opacity=1.5)
    with pytest.raises(ValueError, match="expected a colour"):
        GhostOverlay(configuration=half_way, color="yellow", opacity=0.5)


def test_direct_motion_is_a_thin_dashed_line_with_one_mark(
    renderer: SceneRenderer, render: RenderConfig
) -> None:
    # A straight line of 0.3 m, sampled every millimeter.
    line = np.column_stack([np.linspace(0.0, 0.3, 301), np.zeros(301), np.ones(301)])
    mark = np.array([0.1, 0.0, 1.0])
    scene = scene_of(renderer)
    before = scene.ngeom + BOX_EDGES

    overlay = direct_path_overlay(render, line, mark)
    renderer.decorate(scene, overlays=[overlay])

    assert (overlay.color, overlay.radius, overlay.dash_length) == ("#e6c86e", 0.003, 0.03)
    assert overlay.direction is None
    added = [scene.geoms[index] for index in range(before, scene.ngeom)]
    pieces, markers = added[:-1], added[-1:]
    # One marker, at the mark, in the colour of the line.
    assert markers[0].type == mujoco.mjtGeom.mjGEOM_SPHERE
    assert markers[0].pos.tolist() == pytest.approx(mark.tolist())
    assert markers[0].rgba.tolist() == pytest.approx([*hex_to_rgb("#e6c86e"), 1.0], abs=1e-6)
    # A solid line of the same positions is thinned to pieces of about its radius, 3 mm.
    solid = scene_of(renderer)
    renderer.decorate(solid, overlays=[dataclasses.replace(overlay, dash_length=None)])
    solid_pieces = solid.ngeom - before - 1
    assert 75 <= solid_pieces <= 100
    # Dashed, every second stretch of 3 cm is left out: half of the pieces are drawn,
    # in five dashes with four gaps between them. Opaque, like every line.
    assert all(piece.type == mujoco.mjtGeom.mjGEOM_CAPSULE for piece in pieces)
    assert all(piece.transparent == 0 and piece.camdist == 0.0 for piece in added)
    assert abs(len(pieces) - solid_pieces / 2) <= 2
    along = np.sort([piece.pos[0] for piece in pieces])
    assert np.all(np.floor(along / 0.03) % 2 == 0)
    assert np.sum(np.diff(along) > 0.02) == 4
    with pytest.raises(ValueError, match="dash_length must be positive"):
        dataclasses.replace(overlay, dash_length=0.0)


def test_path_is_a_line_of_capsules_with_a_marker_per_waypoint(
    renderer: SceneRenderer, render: RenderConfig
) -> None:
    line = np.array([[0.0, 0.0, 1.0], [0.1, 0.0, 1.0], [0.1, 0.2, 1.0], [0.1, 0.2, 1.5]])
    waypoints = line[[0, 3]]
    scene = scene_of(renderer)
    before = scene.ngeom + BOX_EDGES

    renderer.decorate(scene, overlays=[planned_path_overlay(render, line, waypoints, Passage.OVER)])

    added = [scene.geoms[index] for index in range(before, scene.ngeom)]
    assert len(added) == 3 + 2 + MARKS
    capsules, markers = added[:3], added[3:5]
    assert [geom.type for geom in capsules] == [mujoco.mjtGeom.mjGEOM_CAPSULE] * 3
    assert [geom.type for geom in markers] == [mujoco.mjtGeom.mjGEOM_SPHERE] * 2
    # Each capsule lies between two neighbours of the line: centered between them, as long
    # as their distance, with the radius of the config, in the one path colour.
    for geom, start, end in zip(capsules, line[:-1], line[1:], strict=True):
        assert geom.pos == pytest.approx((start + end) / 2.0)
        assert geom.size[0] == pytest.approx(0.006)
        assert 2.0 * geom.size[2] == pytest.approx(np.linalg.norm(end - start))
        assert geom.rgba.tolist() == pytest.approx([*hex_to_rgb(PATH), 1.0], abs=1e-6)
    for geom, position in zip(markers, waypoints, strict=True):
        assert geom.pos == pytest.approx(position)
        assert geom.size[0] == pytest.approx(0.02)
        assert geom.rgba.tolist() == pytest.approx([*hex_to_rgb(WAYPOINT), 1.0], abs=1e-6)
    # Decorations cast no shadow and glow, so they keep their colour in a shadow.
    assert all(geom.castshadow == 0 for geom in added)
    assert all(geom.emission == pytest.approx(0.3) for geom in added)
    assert all(geom.category == mujoco.mjtCatBit.mjCAT_DECOR for geom in added)


def test_direction_of_a_path_is_marked_at_its_start_its_goal_and_in_between(
    renderer: SceneRenderer, render: RenderConfig
) -> None:
    # One meter along x, from the start at the origin of the line to the goal.
    start, goal = np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 1.0])
    line = np.linspace(start, goal, 101)
    scene = scene_of(renderer)
    before = scene.ngeom + BOX_EDGES

    renderer.decorate(scene, overlays=[planned_path_overlay(render, line, line[[0, -1]], None)])

    marks = [scene.geoms[index] for index in range(scene.ngeom - MARKS, scene.ngeom)]
    ring, goal_marker, arrow = marks[:RING], marks[RING], marks[RING + 1]
    # A horizontal ring of the configured radius around the start, closed.
    for piece in ring:
        assert piece.type == mujoco.mjtGeom.mjGEOM_CAPSULE
        assert piece.pos[2] == pytest.approx(1.0)
        # The middle of a chord lies just inside the circle.
        assert np.linalg.norm(piece.pos - start) == pytest.approx(
            0.06 * math.cos(math.pi / RING), abs=1e-6
        )
    assert sum(2.0 * piece.size[2] for piece in ring) == pytest.approx(
        2 * RING * 0.06 * math.sin(math.pi / RING)
    )
    # A filled marker at the goal, larger than a waypoint marker.
    assert goal_marker.type == mujoco.mjtGeom.mjGEOM_SPHERE
    assert goal_marker.pos == pytest.approx(goal)
    assert goal_marker.size[0] == pytest.approx(0.026)
    # An arrow of the configured length around the middle of the path. MuJoCo draws an
    # arrow from its position along its z-axis: it points toward the goal.
    assert arrow.type == mujoco.mjtGeom.mjGEOM_ARROW
    assert arrow.pos == pytest.approx([0.5 - 0.08, 0.0, 1.0])
    assert arrow.mat.reshape(3, 3)[:, 2] == pytest.approx([1.0, 0.0, 0.0], abs=1e-6)
    assert arrow.size[2] == pytest.approx(0.16)
    for mark in marks:
        assert mark.rgba.tolist() == pytest.approx([*hex_to_rgb(WAYPOINT), 1.0], abs=1e-6)
    # Nothing but the line, the two waypoints and the marks was added.
    assert scene.ngeom - before == len(marks) + 2 + sum(
        geom.type == mujoco.mjtGeom.mjGEOM_CAPSULE
        for geom in (scene.geoms[index] for index in range(before, scene.ngeom - MARKS - 2))
    )


def test_arrow_sits_in_the_longest_stretch_between_two_waypoints(
    renderer: SceneRenderer, render: RenderConfig
) -> None:
    # Waypoints at 0, 0.2 and 1 m along the line: the longest stretch is from 0.2 to 1.
    line = np.linspace([0.0, 0.0, 1.0], [1.0, 0.0, 1.0], 101)
    waypoints = line[[0, 20, 100]]
    scene = scene_of(renderer)

    renderer.decorate(scene, overlays=[planned_path_overlay(render, line, waypoints, None)])

    arrow = scene.geoms[scene.ngeom - 1]
    assert arrow.type == mujoco.mjtGeom.mjGEOM_ARROW
    # 0.16 m long around the middle of the stretch at 0.6 m, pointing toward the goal.
    assert arrow.pos == pytest.approx([0.6 - 0.08, 0.0, 1.0])
    assert arrow.mat.reshape(3, 3)[:, 2] == pytest.approx([1.0, 0.0, 0.0], abs=1e-6)


def test_arrow_is_not_longer_than_the_stretch_it_sits_in(
    renderer: SceneRenderer, render: RenderConfig
) -> None:
    # A path of 10 cm, shorter than the arrow of 16 cm.
    line = np.linspace([0.0, 0.0, 1.0], [0.1, 0.0, 1.0], 11)
    scene = scene_of(renderer)

    renderer.decorate(scene, overlays=[planned_path_overlay(render, line, line[[0, -1]], None)])

    arrow = scene.geoms[scene.ngeom - 1]
    assert arrow.pos == pytest.approx([0.0, 0.0, 1.0], abs=1e-9)
    assert arrow.size[2] == pytest.approx(0.1)


def test_dense_positions_are_thinned_to_the_radius_of_the_line(
    renderer: SceneRenderer, render: RenderConfig
) -> None:
    # 1001 positions 1 mm apart, drawn as a raw path with a radius of 2.5 mm.
    line = np.column_stack([np.linspace(0.0, 1.0, 1001), np.zeros(1001), np.ones(1001)])
    scene = scene_of(renderer, max_geoms=400)
    before = scene.ngeom + BOX_EDGES

    renderer.decorate(scene, overlays=[raw_path_overlay(render, line)])

    capsules = [scene.geoms[index] for index in range(before, scene.ngeom)]
    # Neighbours at least one radius of 2.5 mm apart, up to the rounding of the positions:
    # about 330 capsules instead of 1,000, none shorter than the radius except the last.
    assert 250 <= len(capsules) <= 334
    lengths = sorted(2.0 * geom.size[2] for geom in capsules)
    assert lengths[1] >= 0.0025 - 1e-9
    # The line still runs from the first to the last position, without a gap.
    ends = sorted(geom.pos[0] - geom.size[2] for geom in capsules)
    assert ends[0] == pytest.approx(0.0)
    assert sum(2.0 * geom.size[2] for geom in capsules) == pytest.approx(1.0, abs=1e-4)


def test_raw_path_is_a_thin_neutral_line_without_markers(
    renderer: SceneRenderer, render: RenderConfig
) -> None:
    line = np.array([[0.0, 0.0, 1.0], [0.5, 0.0, 1.0]])
    scene = scene_of(renderer)
    before = scene.ngeom + BOX_EDGES

    renderer.decorate(scene, overlays=[raw_path_overlay(render, line)])

    assert scene.ngeom == before + 1
    assert scene.geoms[before].size[0] == pytest.approx(0.0025)
    assert scene.geoms[before].rgba.tolist() == pytest.approx(
        [*hex_to_rgb("#8a96a8"), 1.0], abs=1e-6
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
    before = scene.ngeom + BOX_EDGES

    renderer.decorate(
        scene,
        overlays=[
            raw_path_overlay(render, line),
            planned_path_overlay(render, line, np.empty((0, 3)), None),
        ],
    )

    # No line, and no marks of a direction that does not exist.
    assert scene.ngeom == before


def test_scene_without_room_is_an_error(renderer: SceneRenderer, render: RenderConfig) -> None:
    line = np.column_stack([np.linspace(0.0, 1.0, 11), np.zeros(11), np.ones(11)])
    scene = scene_of(renderer)
    full = mujoco.MjvScene(renderer.model, maxgeom=scene.ngeom + BOX_EDGES + 5)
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
        renderer.decorate(
            mujoco.MjvScene(renderer.model, maxgeom=BOX_EDGES + 2), ghost=np.array(SCENE.q_goal)
        )
    with pytest.raises(ValueError, match="no room for the 9 edges of the obstacles"):
        renderer.decorate(mujoco.MjvScene(renderer.model, maxgeom=BOX_EDGES - 1))
    with pytest.raises(ValueError, match="expected a configuration of shape"):
        renderer.decorate(scene, ghost=np.zeros(2))


def test_path_has_one_colour_unless_paths_are_coloured_by_class(
    render: RenderConfig, render_by_class: RenderConfig
) -> None:
    assert [path_color(render, passage) for passage in (*Passage, None)] == [PATH] * 5
    assert [path_color(render_by_class, passage) for passage in Passage] == [
        "#338ced",
        "#e76624",
        "#00a888",
        "#d28e05",
    ]
    # A path without a label has no class colour.
    assert path_color(render_by_class, None) == PATH
    line = np.array([[0.0, 0.0, 1.0], [0.5, 0.0, 1.0]])
    assert planned_path_overlay(render, line, line, Passage.LEFT).color == PATH
    by_class = planned_path_overlay(render_by_class, line, line, Passage.LEFT)
    assert by_class.color == "#338ced"
    # The markers keep their colour either way.
    assert by_class.waypoint_color == WAYPOINT
    assert by_class.direction.color == WAYPOINT


def test_fixed_camera_stays_when_scenes_are_not_framed(renderer: SceneRenderer) -> None:
    pose = renderer.frame([np.array(SCENE.q_start), np.array(SCENE.q_goal)])

    assert pose.lookat == (0.0, 0.0, 0.35)
    assert pose.distance == 2.2
    assert renderer.camera().distance == pytest.approx(2.2)


def in_picture(
    point: np.ndarray, radius: float, pose: CameraPose, aspect: float
) -> tuple[float, float]:
    """How much room a sphere has to the nearer border of the picture, across and upward.

    As shares of half the width and half the height of the picture at the depth of the
    sphere: positive inside, negative outside. The camera is that of the test config.
    """
    forward, right, up = camera_axes(2.35, -0.38)
    seen = np.asarray(point) - (np.array(pose.lookat) - pose.distance * forward)
    depth = seen @ forward
    assert depth > 0.0
    half_height = depth * math.tan(0.785 / 2.0)
    return (
        1.0 - (abs(seen @ right) + radius) / (half_height * aspect),
        1.0 - (abs(seen @ up) + radius) / half_height,
    )


def test_camera_frames_the_robot_the_box_and_the_path(
    arm3: RobotConfig, auto_frame: RenderConfig, fixtures_root: Path
) -> None:
    renderer = SceneRenderer(arm3, SCENE, auto_frame, fixtures_root)
    line = np.array([[0.9, -0.5, 0.5], [0.9, 0.0, 1.6], [0.9, 0.5, 0.5]])
    overlay = planned_path_overlay(auto_frame, line, line, None)
    start, goal = np.array(SCENE.q_start), np.array(SCENE.q_goal)

    without_path = renderer.frame([start, goal])
    pose = renderer.frame([start, goal], [overlay])

    # The path reaches higher than the arm: the camera steps back and looks higher.
    assert pose.distance > without_path.distance
    assert pose.lookat[2] > without_path.lookat[2]
    camera = renderer.camera()
    assert camera.lookat.tolist() == pytest.approx(list(pose.lookat))
    assert camera.distance == pytest.approx(pose.distance)
    # Everything that is shown lies inside the picture of 4:3: the tips of the arm at the
    # start and at the goal, the box, the path, and the marks at its two ends with their
    # sizes (a ring of 0.06 m around the start, a marker of 0.026 m at the goal).
    shown = [
        ([math.cos(-0.5), math.sin(-0.5), 0.5], 0.0),
        ([0.0, 0.0, 0.5], 0.0),
        (list(BOX.position), 0.0),
        (line[1], 0.02),
        (line[0], 0.06 + 0.006),
        (line[2], 0.026),
    ]
    room = [in_picture(point, radius, pose, 160 / 120) for point, radius in shown]
    assert min(min(pair) for pair in room) > 0.0
    # And not from far away: something comes close to a border of the picture.
    assert min(min(pair) for pair in room) < 0.25


def test_camera_frames_a_box_far_from_the_robot(
    arm3: RobotConfig, auto_frame: RenderConfig, fixtures_root: Path
) -> None:
    # A box 3 m to the side, where no link of the arm reaches.
    far_box = Obstacle(position=(0.0, 3.0, 0.5), size=(0.2, 0.2, 0.2), yaw=0.0)
    scene = Scene(q_start=SCENE.q_start, q_goal=SCENE.q_goal, obstacles=(far_box,))
    near = SceneRenderer(arm3, SCENE, auto_frame, fixtures_root)
    far = SceneRenderer(arm3, scene, auto_frame, fixtures_root)
    ends = [np.array(SCENE.q_start), np.array(SCENE.q_goal)]

    pose = far.frame(ends)

    assert pose.distance > 1.5 * near.frame(ends).distance
    corners = [
        np.array(far_box.position) + 0.1 * np.array([x, y, z])
        for x in (-1, 1)
        for y in (-1, 1)
        for z in (-1, 1)
    ]
    assert all(min(in_picture(corner, 0.0, pose, 160 / 120)) > 0.0 for corner in corners)


def test_wider_image_lets_the_camera_come_closer_to_a_wide_scene(
    arm3: RobotConfig, render_config_data: Callable[[], dict], fixtures_root: Path
) -> None:
    # The arm sweeps from one side to the other with a box far to its side: a scene that
    # is much wider than it is high.
    far_box = Obstacle(position=(1.5, 1.5, 0.5), size=(0.2, 0.2, 0.2), yaw=0.0)
    scene = Scene(q_start=SCENE.q_start, q_goal=SCENE.q_goal, obstacles=(far_box,))
    ends = [np.array(SCENE.q_start), np.array(SCENE.q_goal)]
    distances = {}
    for width in (120, 240):
        data = render_config_data()
        data["camera"]["auto_frame"] = True
        data["image"] |= {"width": width, "height": 120}
        renderer = SceneRenderer(arm3, scene, from_dict(RenderConfig, data), fixtures_root)
        distances[width] = renderer.frame(ends).distance

    assert distances[240] < 0.75 * distances[120]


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


def test_direction_marks_need_sizes_and_a_colour() -> None:
    valid = {
        "start_ring_radius": 0.05,
        "goal_marker_radius": 0.02,
        "arrow_length": 0.1,
        "arrow_radius": 0.01,
        "color": "#ffffff",
    }

    assert DirectionMarks(**valid).arrow_length == 0.1
    with pytest.raises(ValueError, match="sizes of the direction marks must be positive"):
        DirectionMarks(**(valid | {"arrow_length": 0.0}))
    with pytest.raises(ValueError, match="expected a colour"):
        DirectionMarks(**(valid | {"color": "white"}))


def test_path_shown_for_its_class_has_the_class_colour_and_no_marks(
    render: RenderConfig, renderer: SceneRenderer
) -> None:
    line = np.array([[0.0, 0.0, 1.0], [0.5, 0.0, 1.0]])

    overlays = [class_path_overlay(render, line, passage) for passage in Passage]

    # The class colour whatever the config says about colouring paths, which is off here.
    assert render.overlay.color_path_by_class is False
    assert [overlay.color for overlay in overlays] == ["#338ced", "#e76624", "#00a888", "#d28e05"]
    assert all(overlay.direction is None and len(overlay.waypoints) == 0 for overlay in overlays)
    assert all(overlay.radius == render.overlay.path_radius for overlay in overlays)
    # Drawn, it is one line and nothing else.
    scene = scene_of(renderer)
    before = scene.ngeom + BOX_EDGES
    renderer.decorate(scene, overlays=overlays[:1])
    assert scene.ngeom == before + 1
    assert scene.geoms[before].rgba.tolist() == pytest.approx(
        [*hex_to_rgb("#338ced"), 1.0], abs=1e-6
    )
