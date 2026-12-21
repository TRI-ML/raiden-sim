"""The sim's on-screen teleop device (``HardwareBackend.teleop_pad``).

A gizmo per arm in the 3D view, a gripper slider per arm and the buttons a
foot pedal would give. Raiden's ``--control viser`` reads it and turns the
gizmos into arm targets; the pad itself only draws and remembers, so the same
pad serves a standalone ``rd --sim`` command in its own process and the
commands attached to a running station (over the station socket).
Poses are 4x4 in the view's world frame.
"""

from __future__ import annotations

import threading
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

HELP = (
    "Drag an arm's gizmo: the arrows and squares move it, the rings turn it, and "
    "the arm follows. The sliders open (1) and close (0) the grippers."
)
EVENTS = ("trigger", "success", "failure", "home")


def _wxyz(T: np.ndarray) -> np.ndarray:
    x, y, z, w = Rotation.from_matrix(np.asarray(T)[:3, :3]).as_quat()
    return np.array([w, x, y, z])


def _pose(position, wxyz) -> np.ndarray:
    T = np.eye(4)
    w, x, y, z = wxyz
    T[:3, :3] = Rotation.from_quat([x, y, z, w]).as_matrix()
    T[:3, 3] = position
    return T


class TeleopPad:
    def __init__(self, server):
        self.server = server
        self._lock = threading.Lock()
        self._sides: tuple[str, ...] = ()
        self._gizmos: dict[str, Any] = {}
        self._sliders: dict[str, Any] = {}
        self._folder = None
        self._poses: dict[str, np.ndarray] = {}
        self._versions: dict[str, int] = {}
        self._dragging: dict[str, bool] = {}
        self._grip: dict[str, float] = {}
        self._events = dict.fromkeys(EVENTS, 0)

    @property
    def enabled(self) -> bool:
        return bool(self._sides)

    def enable(self, sides) -> None:
        sides = tuple(sides)
        if sides == self._sides:
            return
        self.disable()
        server = self.server
        for side in sides:
            g = server.scene.add_transform_controls(
                f"/teleop/{side}", scale=0.18, line_width=3.0, depth_test=False
            )
            self._gizmos[side] = g
            with self._lock:
                self._poses.setdefault(side, np.eye(4))
                self._versions.setdefault(side, 0)
                self._dragging[side] = False

            @g.on_update
            def _(event, side=side) -> None:
                T = _pose(event.target.position, event.target.wxyz)
                with self._lock:
                    self._poses[side] = T
                    self._versions[side] += 1
                    self._dragging[side] = getattr(event, "phase", "end") != "end"

        self._folder = server.gui.add_folder("Teleop")
        with self._folder:
            server.gui.add_markdown(HELP)
            for side in sides:
                slider = server.gui.add_slider(
                    f"{side.capitalize()} gripper", 0.0, 1.0, 0.01, 1.0
                )
                slider.on_update(lambda _, s=side, h=slider: self._set(s, h.value))
                self._sliders[side] = slider
            for label, name in (
                ("Gizmos back to the arms", "home"),
                ("Trigger (start/stop recording; ends teleop)", "trigger"),
                ("Success", "success"),
                ("Failure", "failure"),
            ):
                server.gui.add_button(label).on_click(lambda _, n=name: self._press(n))
        self._sides = sides

    def disable(self) -> None:
        for handle in self._gizmos.values():
            try:
                handle.remove()
            except Exception:
                pass
        if self._folder is not None:
            try:
                self._folder.remove()
            except Exception:
                pass
        self._gizmos.clear()
        self._sliders.clear()
        self._folder = None
        self._sides = ()

    def _set(self, side: str, value: float) -> None:
        with self._lock:
            self._grip[side] = float(value)

    def _press(self, name: str) -> None:
        with self._lock:
            self._events[name] += 1

    # -- the protocol -----------------------------------------------------------------
    def state(self) -> dict[str, Any]:
        with self._lock:
            return {
                "poses": {
                    s: (self._poses[s].copy(), self._versions[s], self._dragging[s])
                    for s in self._sides
                },
                "grip": dict(self._grip),
                "events": dict(self._events),
            }

    def show(self, side: str, pose) -> None:
        g = self._gizmos.get(side)
        T = np.asarray(pose, dtype=float)
        with self._lock:
            if side in self._poses:
                self._poses[side] = T.copy()
        if g is not None:
            g.position, g.wxyz = T[:3, 3], _wxyz(T)

    def set_grip(self, side: str, value: float) -> None:
        with self._lock:
            self._grip[side] = float(value)
        slider = self._sliders.get(side)
        if slider is not None:
            slider.value = float(value)


class RemotePad:
    """A running station's pad, for a command attached to it."""

    def __init__(self, link):
        self._link = link

    def _call(self, name: str, *args):
        return self._link.call("pad", name, args)

    def enable(self, sides) -> None:
        self._call("enable", list(sides))

    def disable(self) -> None:
        self._call("disable")

    def state(self) -> dict[str, Any]:
        return self._call("state")

    def show(self, side: str, pose) -> None:
        self._call("show", side, np.asarray(pose, dtype=float))

    def set_grip(self, side: str, value: float) -> None:
        self._call("set_grip", side, float(value))
