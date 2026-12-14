"""Tests of the viewer loop of movefree.viz.window with a stand-in for the MuJoCo viewer."""

from __future__ import annotations

import sys
import types
from collections.abc import Iterator
from contextlib import AbstractContextManager, nullcontext
from typing import Any, Never

import numpy as np
import pytest

from movefree.viz import ViewerWindowError, WindowClip, play_clips_in_window, play_in_window


class FakeCamera:
    def __init__(self) -> None:
        self.type = None
        self.lookat = np.zeros(3)
        self.distance = self.azimuth = self.elevation = None


class FakeViewer:
    """Counts the frames it shows; closes after ``close_after`` of them, if given."""

    def __init__(self, close_after: int | None = None) -> None:
        self.cam = FakeCamera()
        self.opt = types.SimpleNamespace(sitegroup=np.ones(6))
        self.user_scn = types.SimpleNamespace(ngeom=5)
        self.synced = 0
        self.close_after = close_after
        # The label shown at each synced frame: the text of set_texts, or None if cleared.
        self.label: str | None = None
        self.labels: list[str | None] = []

    def __enter__(self) -> FakeViewer:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def lock(self) -> AbstractContextManager[None]:
        return nullcontext()

    def is_running(self) -> bool:
        return self.close_after is None or self.synced < self.close_after

    def sync(self) -> None:
        self.synced += 1
        self.labels.append(self.label)

    def set_texts(self, texts: tuple) -> None:
        _font, _place, self.label, _second = texts

    def clear_texts(self) -> None:
        self.label = None


class FakeRenderer:
    model = data = object()
    option = types.SimpleNamespace(sitegroup=np.zeros(6))

    def __init__(self) -> None:
        self.shown: list[np.ndarray] = []
        self.decorations: list[tuple] = []

    def camera(self) -> types.SimpleNamespace:
        return types.SimpleNamespace(
            type=1, lookat=np.array([1.0, 2.0, 3.0]), distance=2.0, azimuth=30.0, elevation=-20.0
        )

    def set_configuration(self, q: np.ndarray) -> None:
        self.shown.append(np.array(q))

    def decorate(
        self,
        scene: types.SimpleNamespace,
        ghost: np.ndarray | None,
        overlays: list,
        camera: FakeCamera | None = None,
    ) -> None:
        self.decorations.append((scene.ngeom, ghost, tuple(overlays), camera))


@pytest.fixture
def viewer_module(monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, Any]]:
    """Puts a stand-in for ``mujoco.viewer`` in place; returns its launch arguments."""
    module = types.ModuleType("mujoco.viewer")
    state = {"viewer": FakeViewer(), "launched": []}

    def launch_passive(model: object, data: object, **options: bool) -> FakeViewer:
        state["launched"].append((model, data, options))
        return state["viewer"]

    module.launch_passive = launch_passive
    monkeypatch.setitem(sys.modules, "mujoco.viewer", module)
    monkeypatch.setattr("mujoco.viewer", module, raising=False)
    state["sleeps"] = []
    monkeypatch.setattr("movefree.viz.window.time.sleep", state["sleeps"].append)
    yield state


FRAMES = np.array([[0.0, 0.0], [0.5, 1.0], [1.0, 2.0]])
GHOST = np.array([1.0, 2.0])


def test_it_plays_every_frame_for_every_loop_with_the_renderer_camera(
    viewer_module: dict[str, Any],
) -> None:
    renderer = FakeRenderer()

    play_in_window(renderer, FRAMES, GHOST, ["path"], frames_per_second=20, loops=2)

    viewer = viewer_module["viewer"]
    assert viewer.synced == 2 * len(FRAMES)
    np.testing.assert_array_equal(np.array(renderer.shown), np.vstack([FRAMES, FRAMES]))
    assert viewer.cam.type == 1
    assert viewer.cam.distance == 2.0
    assert viewer.cam.azimuth == 30.0
    assert viewer.cam.elevation == -20.0
    np.testing.assert_array_equal(viewer.cam.lookat, [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(viewer.opt.sitegroup, renderer.option.sitegroup)
    (launch,) = viewer_module["launched"]
    assert launch[2] == {"show_left_ui": False, "show_right_ui": False}
    # The user scene is emptied before every frame is decorated, with the ghost and paths.
    assert all(ngeom == 0 for ngeom, *_ in renderer.decorations)
    assert all(
        ghost is GHOST and overlays == ("path",) for _, ghost, overlays, _ in renderer.decorations
    )
    # The edges of the box follow the camera of the window, which can be moved.
    assert all(camera is viewer.cam for *_, camera in renderer.decorations)
    # Real time: after every frame it waits for the rest of the frame time.
    sleeps = viewer_module["sleeps"]
    assert len(sleeps) == 2 * len(FRAMES)
    assert all(0.0 <= seconds <= 1.0 / 20 for seconds in sleeps)
    assert max(sleeps) > 0.0


def test_it_stops_when_the_window_is_closed(viewer_module: dict[str, Any]) -> None:
    viewer_module["viewer"] = FakeViewer(close_after=4)
    renderer = FakeRenderer()

    play_in_window(renderer, FRAMES, None, [], frames_per_second=20)

    assert viewer_module["viewer"].synced == 4


def test_a_viewer_that_cannot_open_raises_its_own_error(
    viewer_module: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_display(*arguments: object, **options: object) -> Never:
        raise RuntimeError("no display")

    monkeypatch.setattr(sys.modules["mujoco.viewer"], "launch_passive", no_display)
    with pytest.raises(ViewerWindowError, match="cannot open a viewer window: no display"):
        play_in_window(FakeRenderer(), FRAMES, None, [], frames_per_second=20)


@pytest.mark.parametrize(
    ("frames_per_second", "loops", "message"),
    [(0, None, "frames_per_second must be at least 1"), (20, 0, "loops must be at least 1")],
)
def test_it_refuses_a_rate_or_loops_below_one(
    viewer_module: dict[str, Any], frames_per_second: int, loops: int | None, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        play_in_window(FakeRenderer(), FRAMES, None, [], frames_per_second, loops)
    assert viewer_module["launched"] == []


def test_clips_play_one_after_another_each_with_its_label(
    viewer_module: dict[str, Any],
) -> None:
    renderer = FakeRenderer()
    other = FRAMES[::-1][:2]
    clips = [
        WindowClip(FRAMES, GHOST, ("blue path",), "RRT-Connect (baseline)"),
        WindowClip(other, None, ("green path",), "MoveFree-IL-Hybrid (CVAE)"),
    ]

    play_clips_in_window(renderer, clips, frames_per_second=20, loops=2)

    viewer = viewer_module["viewer"]
    once = ["RRT-Connect (baseline)"] * len(FRAMES) + ["MoveFree-IL-Hybrid (CVAE)"] * len(other)
    assert viewer.labels == once + once
    np.testing.assert_array_equal(np.array(renderer.shown), np.vstack([FRAMES, other] * 2))
    # Each clip is drawn with its own ghost and paths.
    decorated = [(ghost, overlays) for _, ghost, overlays, _ in renderer.decorations]
    assert decorated[: len(FRAMES)] == [(GHOST, ("blue path",))] * len(FRAMES)
    assert decorated[len(FRAMES) : len(FRAMES) + len(other)] == [(None, ("green path",))] * len(
        other
    )


def test_a_clip_without_a_label_clears_the_text(viewer_module: dict[str, Any]) -> None:
    clips = [WindowClip(FRAMES[:1], None, (), "labelled"), WindowClip(FRAMES[:1], None, ())]

    play_clips_in_window(FakeRenderer(), clips, frames_per_second=20, loops=1)

    assert viewer_module["viewer"].labels == ["labelled", None]


def test_no_clip_is_refused(viewer_module: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="at least one clip"):
        play_clips_in_window(FakeRenderer(), [], frames_per_second=20)
    assert viewer_module["launched"] == []
