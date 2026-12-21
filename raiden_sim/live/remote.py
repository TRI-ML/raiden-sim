"""``rd --sim`` attached to a running sim station (``raiden-sim station``).

:func:`raiden_sim.backend.create_backend` returns an :class:`AttachedSimBackend`
when a station answers on the sim configuration directory's socket. The
command then uses that station's world, arms and cameras instead of building
its own: followers are proxied over the socket, and cameras are the same
:class:`~raiden_sim.camera.SimCamera` a standalone command uses, reading the
station's frames from shared memory. Leader arms stay local, as with a
standalone ``--sim`` command, so a station's real leaders can drive it.
"""

from __future__ import annotations

import os
import socket
import sys
import threading
import time
from multiprocessing import resource_tracker, shared_memory
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import numpy as np
from raiden.hardware import HardwareBackend

from raiden_sim.live import wire

#: Options an attached command may pass; the rest belong to the station.
ATTACH_OPTIONS = frozenset({"station", "config_dir", "task"})


class StationError(RuntimeError):
    """The station refused a request (its message says why)."""


class _Link:
    """One request at a time on the station socket."""

    def __init__(self, path: Path):
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._sock.connect(str(path))
        self._lock = threading.Lock()

    def call(self, method: str, *args):
        with self._lock:
            wire.send(self._sock, (method, args))
            reply = wire.recv(self._sock)
        if reply[0] == "ok":
            return reply[1]
        _, kind, message = reply
        raise StationError(f"sim station: {kind}: {message}")

    def close(self) -> None:
        try:
            self._sock.close()
        except OSError:
            pass


class RemoteArm:
    """A follower of the running station (i2rt Robot protocol, as SimArm)."""

    def __init__(self, link: _Link, handle: int, side: str):
        self._link, self._handle, self.side = link, handle, side
        self.closed = False

    def _call(self, name: str, *args):
        return self._link.call("arm", self._handle, name, args)

    def num_dofs(self) -> int:
        return 7

    def get_joint_pos(self) -> np.ndarray:
        return self._call("get_joint_pos")

    def get_joint_state(self) -> dict[str, np.ndarray]:
        return self._call("get_joint_state")

    def command_joint_pos(self, joint_pos: np.ndarray) -> None:
        if not self.closed:
            self._call("command_joint_pos", np.asarray(joint_pos, dtype=float))

    def command_joint_state(self, joint_state: dict[str, np.ndarray]) -> None:
        self.command_joint_pos(joint_state["pos"])

    def command_target_vel(self, joint_vel: np.ndarray) -> None:
        raise NotImplementedError("The simulated YAM accepts position targets only")

    def get_observations(self) -> dict[str, np.ndarray]:
        return self._call("get_observations")

    def get_robot_info(self) -> dict[str, Any]:
        return self._call("get_robot_info")

    def update_kp_kd(self, kp: np.ndarray, kd: np.ndarray) -> None:
        self._call("update_kp_kd", np.asarray(kp), np.asarray(kd))

    def close(self) -> None:
        """Detach; the station's arm keeps holding its last target."""
        if not self.closed:
            self.closed = True
            try:
                self._link.call("close_arm", self._handle)
            except (OSError, ConnectionError, StationError):
                pass


#: Cameras open their blocks from their own threads: one swap of
#: ``resource_tracker.register`` at a time, or a thread restores the real one while
#: another is opening, that block is tracked, and this process's exit unlinks it.
_ATTACH_LOCK = threading.Lock()


def _attach(name: str) -> shared_memory.SharedMemory:
    """Open the station's block without tracking it: a tracked block is unlinked
    when this process exits, and the station owns it."""
    try:
        return shared_memory.SharedMemory(name=name, track=False)  # Python 3.13+
    except TypeError:
        pass
    with _ATTACH_LOCK:
        register = resource_tracker.register
        resource_tracker.register = lambda *args, **kwargs: None
        try:
            return shared_memory.SharedMemory(name=name)
        finally:
            resource_tracker.register = register


class _SharedFrames:
    """The station's renderer as a :class:`SimCamera` sees it: frames from shared memory."""

    def __init__(self, info: Mapping[str, Any]):
        self.fps = float(info["fps"])
        self.depth = bool(info["depth"])
        self._info = info
        self._shm: dict[str, shared_memory.SharedMemory] = {}
        self._slots: dict[str, wire.FrameSlots] = {}

    def _slots_for(self, name: str) -> wire.FrameSlots:
        """Camera ``name``'s block, opened on first use (one camera's trouble stays its own)."""
        if name not in self._slots:
            cam = self._info["cameras"][name]
            shm = _attach(cam["shm"])
            self._shm[name] = shm
            self._slots[name] = wire.FrameSlots(
                shm.buf,
                width=cam["width"],
                height=cam["height"],
                depth=self.depth,
                nq=int(self._info["nq"]),
            )
        return self._slots[name]

    def wait_frame(self, name: str, after: int, timeout: float = 1.0):
        slots = self._slots_for(name)
        deadline = time.monotonic() + timeout
        while True:
            frame = slots.read(after)
            if frame is not None:
                return frame
            if time.monotonic() >= deadline:
                return None
            time.sleep(0.002)

    def close(self) -> None:
        self._slots.clear()
        for shm in self._shm.values():
            try:
                shm.close()
            except BufferError:
                pass  # a camera still holds a view; the OS frees it at exit
        self._shm.clear()


class AttachedSimBackend(HardwareBackend):
    """``--sim`` hardware served by a running ``raiden-sim station``."""

    name = "sim"
    capabilities = frozenset()
    data_namespace = "sim"

    def __init__(self, options: Mapping[str, str], path: Path):
        from raiden_sim.backend import SUPPORTED_COMMANDS

        self.supported_commands = SUPPORTED_COMMANDS
        extra = sorted(set(options) - ATTACH_OPTIONS)
        if extra:
            raise ValueError(
                "A sim station is running, and it sets "
                + ", ".join(f"--sim-{k}" for k in extra)
                + ". Change them in the station, or pass --sim-station false "
                "to build a separate world."
            )
        self._link = _Link(path)
        self.info = self._link.call(
            "hello", {"pid": os.getpid(), "command": " ".join(sys.argv[1:]) or "rd"}
        )
        task = options.get("task")
        if task and task != self.info["task"]:
            self._link.close()
            raise ValueError(
                f"The running sim station has {self.info['task']!r} loaded, not "
                f"{task!r}. Switch the task in the station, or pass "
                "--sim-station false to build a separate world."
            )
        self._frames: _SharedFrames | None = None
        self._arms: list[RemoteArm] = []
        print(
            f"[sim] attached to the sim station (pid {self.info['pid']}): "
            f"{self.info['task']}, config {self.info['config_dir']}",
            flush=True,
        )

    # -- HardwareBackend ----------------------------------------------------------
    def config_dir(self) -> Path:
        return Path(self.info["config_dir"])

    def station_name(self) -> str:
        return self.info["station_name"]

    def missing_can_interfaces(self, interfaces: Sequence[str]) -> list[str]:
        leaders = [name for name in interfaces if "leader" in name]
        if not leaders:
            return []
        from raiden.hardware import StationBackend

        return StationBackend().missing_can_interfaces(leaders)

    def make_arm(self, *, role: str, side: str, channel: str, gripper_type):
        if role == "leader":
            from raiden.hardware import StationBackend

            return StationBackend().make_arm(
                role=role, side=side, channel=channel, gripper_type=gripper_type
            )
        arm = RemoteArm(self._link, self._link.call("make_arm", side), side)
        self._arms.append(arm)
        return arm

    def make_camera(self, *, name: str, camera_type: str, serial: Any, fps: int):
        cams = self.info["cameras"]
        if name not in cams:
            raise ValueError(f"The simulated station has no camera {name!r}")
        if self._frames is None:
            self._frames = _SharedFrames(self.info)
        from raiden_sim.camera import SimCamera

        c = cams[name]
        spec = SimpleNamespace(
            name=c["name"],
            role=c["role"],
            width=c["width"],
            height=c["height"],
            K=np.asarray(c["K"]),
            parent_body=c["parent_body"],
            parent_from_camera=np.asarray(c["parent_from_camera"]),
        )
        return SimCamera(spec, self._frames, dict(self.info["camera_identity"]))

    def provenance(self) -> Mapping[str, Any]:
        return self._link.call("provenance")

    # -- sim extras (as SimBackend) ------------------------------------------------
    def viser_server(self):
        """The 3D view lives in the station process."""
        return None

    def teleop_pad(self):
        """The station's gizmos, sliders and pedal buttons (``--control viser``)."""
        from raiden_sim.live.pad import RemotePad

        return RemotePad(self._link)

    def grasp_pose(self, side: str, joints: Sequence[float]) -> np.ndarray:
        return self._link.call("grasp_pose", side, list(map(float, joints)))

    def check(self) -> None:
        self._link.call("check")

    def close(self) -> None:
        for arm in self._arms:
            arm.close()
        self._arms.clear()
        if self._frames is not None:
            self._frames.close()
            self._frames = None
        self._link.close()
