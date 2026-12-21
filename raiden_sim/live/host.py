"""Serve a running sim station to the ``rd --sim`` commands that attach to it.

A real station's hardware outlives the commands that use it; ``raiden-sim
station`` does the same for the simulation. It builds one task world and keeps
it running, and each ``rd <command> --sim`` started meanwhile attaches to it
(:mod:`raiden_sim.live.remote`) instead of building a world of its own. Commands run
unchanged, each in its own process, as on a station: followers are served over
a Unix socket and every camera's frames are published in shared memory
(:mod:`raiden_sim.live.wire`). When a command exits, however it exits, its arms are
released and keep holding their last targets, like a real arm whose driver quit.
"""

from __future__ import annotations

import itertools
import os
import socket
import threading
import time
import traceback
from multiprocessing import shared_memory
from pathlib import Path
from typing import Any, Callable

from raiden_sim.live import wire

#: Block names stay unique for the station's whole life (task switches make new ones).
_GENERATION = itertools.count()

#: Arm methods a client may call (i2rt's Robot protocol, as SimArm serves it).
_ARM_METHODS = frozenset(
    {
        "get_joint_pos",
        "get_joint_state",
        "command_joint_pos",
        "command_joint_state",
        "get_observations",
        "get_robot_info",
        "update_kp_kd",
    }
)


class StationHost:
    """The socket and shared-memory side of a running sim station."""

    def __init__(self, backend, path: Path):
        self.backend = backend
        self.path = Path(path)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._handles = itertools.count(1)
        self._arms: dict[int, tuple[int, Any]] = {}  # handle -> (client, SimArm)
        self._clients: dict[int, dict[str, Any]] = {}  # client -> hello info
        self._client_ids = itertools.count(1)
        self.on_change: Callable[[], None] | None = None  # clients came or went
        self._pad_owner: int | None = None  # the client using the teleop pad
        self._shm: dict[str, shared_memory.SharedMemory] = {}
        self._slots: dict[str, wire.FrameSlots] = {}
        self._threads: list[threading.Thread] = []
        for name in backend.world.cameras:
            self._new_block(name)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            self.path.unlink()  # a stale socket; callers check for a live station first
        self._server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._server.bind(str(self.path))
        os.chmod(self.path, 0o600)
        self._server.listen(16)
        for name in self._slots:
            self._spawn(self._publish, name)
        self._spawn(self._accept)

    def _new_block(self, name: str) -> None:
        """A fresh shared-memory block for camera ``name`` (its frames start over)."""
        spec, b = self.backend.world.cameras[name], self.backend
        size = wire.FrameSlots.size(
            width=spec.width,
            height=spec.height,
            depth=b.renderer.depth,
            nq=b.world.model.nq,
        )
        # macOS caps shared-memory names at 31 characters.
        index = list(b.world.cameras).index(name)
        shm = shared_memory.SharedMemory(
            name=f"rs{os.getpid()}c{index}g{next(_GENERATION)}",
            create=True,
            size=size,
        )
        slots = wire.FrameSlots(
            shm.buf,
            width=spec.width,
            height=spec.height,
            depth=b.renderer.depth,
            nq=b.world.model.nq,
        )
        old = self._shm.get(name)
        self._shm[name], self._slots[name] = shm, slots
        if old is not None:
            try:
                old.close()
                old.unlink()
            except (FileNotFoundError, BufferError):
                pass

    def _heal_blocks(self) -> None:
        """Recreate any camera block that can no longer be opened by name.

        A block stays mapped here even when its name is gone (unlinked by
        something else), but a new command could not attach to it."""
        from raiden_sim.live.remote import _attach

        for name, shm in list(self._shm.items()):
            try:
                _attach(shm.name).close()
            except FileNotFoundError:
                print(
                    f"[station] {name}: frame buffer was removed; recreating it",
                    flush=True,
                )
                self._new_block(name)

    # -- what clients see ---------------------------------------------------------
    def describe(self) -> dict[str, Any]:
        self._heal_blocks()
        b = self.backend
        cameras = {
            name: {
                "shm": self._shm[name].name,
                "name": spec.name,
                "role": spec.role,
                "width": spec.width,
                "height": spec.height,
                "K": spec.K,
                "parent_body": spec.parent_body,
                "parent_from_camera": spec.parent_from_camera,
            }
            for name, spec in b.world.cameras.items()
        }
        from raiden_sim import __version__

        return {
            "pid": os.getpid(),
            "task": b.task.name,
            "config_dir": str(b.config_dir()),
            "station_name": b.station_name(),
            "fps": b.renderer.fps,
            "depth": b.renderer.depth,
            "nq": b.world.model.nq,
            "cameras": cameras,
            "camera_identity": {
                "raiden_sim": __version__,
                "assets": b.bundle.provenance(),
                "task": b.world.provenance["task"],
            },
        }

    def clients(self) -> list[dict[str, Any]]:
        """The attached commands: their hello info and the arms they hold."""
        with self._lock:
            held: dict[int, list[str]] = {}
            for client, arm in self._arms.values():
                held.setdefault(client, []).append(arm.info_side)
            return [
                {**info, "arms": sorted(held.get(cid, []))}
                for cid, info in self._clients.items()
            ]

    def busy(self) -> bool:
        """A command is attached (the world must not be rebuilt under it)."""
        with self._lock:
            return bool(self._clients)

    # -- threads ------------------------------------------------------------------
    def _spawn(self, target, *args) -> None:
        t = threading.Thread(target=target, args=args, daemon=True)
        t.start()
        self._threads.append(t)

    def _publish(self, name: str) -> None:
        renderer, last = self.backend.renderer, 0
        while not self._stop.is_set():
            frame = renderer.wait_frame(name, last, timeout=0.5)
            if frame is not None:
                slots = self._slots.get(name)  # a healed block replaces it
                if slots is not None:
                    slots.write(frame)
                last = frame.seq

    def _accept(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._server.accept()
            except OSError:
                return
            self._spawn(self._serve, conn)

    def _serve(self, conn: socket.socket) -> None:
        cid = next(self._client_ids)
        try:
            while not self._stop.is_set():
                method, args = wire.recv(conn)
                try:
                    reply = ("ok", self._dispatch(cid, method, args))
                except Exception as error:  # the client re-raises it
                    reply = ("err", type(error).__name__, str(error))
                    if not isinstance(error, (ValueError, KeyError)):
                        traceback.print_exc()
                wire.send(conn, reply)
        except (ConnectionError, OSError, EOFError):
            pass
        finally:
            conn.close()
            self._drop_client(cid)

    def _drop_client(self, cid: int) -> None:
        with self._lock:
            mine = [h for h, (c, _) in self._arms.items() if c == cid]
            arms = [self._arms.pop(h)[1] for h in mine]
            had = self._clients.pop(cid, None) is not None
        for arm in arms:
            arm.close()  # the arm keeps holding its last target
        if self._pad_owner == cid:
            self._pad_owner = None
            pad = self.backend.teleop_pad()
            if pad is not None:
                pad.disable()
        if had and self.on_change is not None:
            self.on_change()

    # -- requests -----------------------------------------------------------------
    def _dispatch(self, cid: int, method: str, args: tuple):
        b = self.backend
        if method == "hello":
            (info,) = args
            with self._lock:
                self._clients[cid] = {
                    "pid": info.get("pid"),
                    "command": info.get("command", "?"),
                    "since": time.time(),
                }
            if self.on_change is not None:
                self.on_change()
            return self.describe()
        if method == "make_arm":
            (side,) = args
            arm = b.make_arm(role="follower", side=side, channel="", gripper_type=None)
            arm.info_side = side
            handle = next(self._handles)
            with self._lock:
                self._arms[handle] = (cid, arm)
            if self.on_change is not None:
                self.on_change()
            return handle
        if method == "arm":
            handle, name, call_args = args
            if name not in _ARM_METHODS:
                raise ValueError(f"arm method {name!r} is not served")
            with self._lock:
                owner, arm = self._arms[handle]
            if owner != cid:
                raise ValueError("that arm belongs to another command")
            return getattr(arm, name)(*call_args)
        if method == "close_arm":
            (handle,) = args
            with self._lock:
                entry = self._arms.pop(handle, None)
            if entry is not None:
                entry[1].close()
            return None
        if method == "pad":
            name, call_args = args
            if name not in ("enable", "disable", "state", "show", "set_grip"):
                raise ValueError(f"pad method {name!r} is not served")
            pad = b.teleop_pad()
            if pad is None:
                raise ValueError("this station has no 3D view")
            if name == "enable":
                self._pad_owner = cid
            return getattr(pad, name)(*call_args)
        if method == "provenance":
            return dict(b.provenance())
        if method == "grasp_pose":
            side, joints = args
            return b.grasp_pose(side, joints)
        if method == "check":
            b.check()
            return None
        raise ValueError(f"unknown request {method!r}")

    def close(self) -> None:
        self._stop.set()
        try:
            self._server.close()
        except OSError:
            pass
        if self.path.exists():
            self.path.unlink()
        for t in self._threads:
            t.join(timeout=1.0)
        self._slots.clear()  # numpy views into the buffers block shm.close()
        for shm in self._shm.values():
            try:
                shm.close()
                shm.unlink()
            except (FileNotFoundError, BufferError):
                pass
        self._shm.clear()


def live_station(path: Path, timeout: float = 1.0) -> bool:
    """A station answers on ``path`` (a leftover socket file does not count)."""
    path = Path(path)
    if not path.exists():
        return False
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(timeout)
            s.connect(str(path))
        return True
    except OSError:
        return False
