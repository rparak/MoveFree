"""Playing motions in the MuJoCo viewer window."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from movefree.viz.scene import PathOverlay, SceneRenderer

if TYPE_CHECKING:
    import mujoco.viewer


class ViewerWindowError(RuntimeError):
    """Raised when no viewer window can be opened."""


@dataclass(frozen=True, eq=False)
class WindowClip:
    """One motion that a viewer window plays.

    Attributes:
        frames: Configurations of the frames, shape ``(frames, dof)`` [rad].
        ghost: Configuration of the see-through robot [rad], or ``None``.
        overlays: Paths to draw.
        label: Text in the top left corner of the window while the motion
            plays, or ``None`` for none.
    """

    frames: np.ndarray
    ghost: np.ndarray | None
    overlays: tuple[PathOverlay, ...]
    label: str | None = None


def play_in_window(
    renderer: SceneRenderer,
    frames: np.ndarray,
    ghost: np.ndarray | None,
    overlays: Sequence[PathOverlay],
    frames_per_second: int,
    loops: int | None = None,
) -> None:
    """Plays one motion in a viewer window, in a loop: ``play_clips_in_window`` with one clip.

    Args:
        renderer: Renderer of the scene.
        frames: Configurations of the frames, shape ``(frames, dof)`` [rad].
        ghost: Configuration of the see-through robot [rad], or ``None``.
        overlays: Paths to draw.
        frames_per_second: Frame rate of the playback.
        loops: Number of playbacks before the window closes; ``None`` to play
            until it is closed.

    Raises:
        ValueError: If the frame rate or the number of loops is not positive.
        ViewerWindowError: If no viewer window can be opened.
    """
    clip = WindowClip(frames=frames, ghost=ghost, overlays=tuple(overlays))
    play_clips_in_window(renderer, [clip], frames_per_second, loops)


def play_clips_in_window(
    renderer: SceneRenderer,
    clips: Sequence[WindowClip],
    frames_per_second: int,
    loops: int | None = None,
) -> None:
    """Plays motions in a viewer window one after another, each with its label, in a loop.

    The loop ends when the window is closed, or after ``loops`` playbacks. The
    window opens with the camera of the renderer: call ``SceneRenderer.frame``
    first to point it at what the motion shows. The window draws the scene in
    one pass: its shadows have harder edges than those of the offscreen
    images, and an edge of the box shows through a ghost in front of it. The
    edges of the box follow the camera when it is moved. On macOS the viewer
    must run on the main thread: start the program with ``mjpython`` instead
    of ``python``.

    Args:
        renderer: Renderer of the scene.
        clips: The motions, played in this order.
        frames_per_second: Frame rate of the playback.
        loops: Number of playbacks of all clips before the window closes;
            ``None`` to play until it is closed.

    Raises:
        ValueError: If there is no clip, or the frame rate or the number of
            loops is not positive.
        ViewerWindowError: If no viewer window can be opened.
    """
    if not clips:
        raise ValueError("there must be at least one clip to play")
    if frames_per_second < 1:
        raise ValueError(f"frames_per_second must be at least 1, got {frames_per_second}")
    if loops is not None and loops < 1:
        raise ValueError(f"loops must be at least 1, got {loops}")
    import mujoco.viewer  # Needs a display; imported only where a window is opened.

    frame_time = 1.0 / frames_per_second
    try:
        viewer = mujoco.viewer.launch_passive(
            renderer.model, renderer.data, show_left_ui=False, show_right_ui=False
        )
    except RuntimeError as err:
        raise ViewerWindowError(f"cannot open a viewer window: {err}") from err
    with viewer:
        camera = renderer.camera()
        with viewer.lock():
            viewer.cam.type = camera.type
            viewer.cam.lookat[:] = camera.lookat
            viewer.cam.distance = camera.distance
            viewer.cam.azimuth = camera.azimuth
            viewer.cam.elevation = camera.elevation
            viewer.opt.sitegroup[:] = renderer.option.sitegroup
        played = 0
        while viewer.is_running() and (loops is None or played < loops):
            for clip in clips:
                if not viewer.is_running():
                    break
                if clip.label is None:
                    viewer.clear_texts()
                else:
                    viewer.set_texts(
                        (
                            mujoco.mjtFontScale.mjFONTSCALE_150,
                            mujoco.mjtGridPos.mjGRID_TOPLEFT,
                            clip.label,
                            None,
                        )
                    )
                _play_clip(viewer, renderer, clip, frame_time)
            played += 1


def _play_clip(
    viewer: mujoco.viewer.Handle, renderer: SceneRenderer, clip: WindowClip, frame_time: float
) -> None:
    """Shows the frames of one clip in real time, until they end or the window closes."""
    for q in clip.frames:
        if not viewer.is_running():
            break
        shown = time.perf_counter()
        with viewer.lock():
            renderer.set_configuration(q)
            # Again for every frame: which edges of the box are seen depends on
            # the camera, which can be moved in the window.
            viewer.user_scn.ngeom = 0
            renderer.decorate(viewer.user_scn, clip.ghost, clip.overlays, camera=viewer.cam)
        viewer.sync()
        time.sleep(max(0.0, frame_time - (time.perf_counter() - shown)))
