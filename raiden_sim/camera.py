"""Simulated cameras for Raiden, and their recording format.

``SimCamera`` behaves like a station camera: ``grab()`` blocks until the next
frame at the camera rate, and while recording each frame is written to disk.
A recording is a ``<camera>.simcam`` directory::

    color.mp4        BGR video at the camera rate (MPEG-4 Part 2)
    timestamps.npy   int64 wall-clock nanoseconds per frame
    qpos.npy         float64 simulation state per frame, for offline re-rendering
    depth/NNNNNN.png 16-bit millimetres per frame (only with --sim-depth)
    camera.json      intrinsics, mount, model and asset identity

Raiden's converter reads these through :func:`open_recording`, registered as
the ``simcam`` camera format.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Optional, Tuple

import cv2
import numpy as np
from raiden.cameras.base import Camera, CameraFrame

from raiden_sim.render.core import Frame, RenderService
from raiden_sim.world.core import CameraSpec

EXTENSION = "simcam"


class SimCamera(Camera):
    def __init__(
        self, spec: CameraSpec, renderer: RenderService, identity: dict[str, Any]
    ):
        self._spec = spec
        self._renderer = renderer
        self._identity = identity
        self._frame: Frame | None = None
        self._last_seq = 0
        self._open = False
        self._lock = threading.Lock()
        self._writer: cv2.VideoWriter | None = None
        self._dir: Path | None = None
        self._timestamps: list[int] = []
        self._qpos: list[np.ndarray] = []
        self._depth_index = 0

    @property
    def name(self) -> str:
        return self._spec.name

    @property
    def serial_number(self) -> str:
        return f"sim:{self._spec.name}"

    @property
    def recording_extension(self) -> str:
        return EXTENSION

    def open(self, enable_depth: bool = False) -> None:
        self._open = True

    def close(self) -> None:
        if self._writer is not None:
            self.stop_recording()
        self._open = False

    def start_recording(self, path: Path, *, compression: Optional[str] = None) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        spec = self._spec
        writer = cv2.VideoWriter(
            str(path / "color.mp4"),
            cv2.VideoWriter_fourcc(*"mp4v"),
            self._renderer.fps,
            (spec.width, spec.height),
        )
        if not writer.isOpened():
            raise RuntimeError(f"Cannot write {path / 'color.mp4'}")
        if self._renderer.depth:
            (path / "depth").mkdir(exist_ok=True)
        info = {
            "schema": "raiden_sim.simcam/1",
            "name": spec.name,
            "role": spec.role,
            "fps": self._renderer.fps,
            "width": spec.width,
            "height": spec.height,
            "K": spec.K.tolist(),
            "parent_body": spec.parent_body,
            "parent_from_camera": spec.parent_from_camera.tolist(),
            "convention": "OpenCV (+X right, +Y down, +Z forward)",
            "depth": self._renderer.depth,
            **self._identity,
        }
        (path / "camera.json").write_text(json.dumps(info, indent=2) + "\n")
        with self._lock:
            self._dir, self._writer = path, writer
            self._timestamps, self._qpos, self._depth_index = [], [], 0

    def stop_recording(self) -> None:
        with self._lock:
            writer, path = self._writer, self._dir
            self._writer = None
            if writer is None:
                return
            writer.release()
            np.save(
                path / "timestamps.npy", np.asarray(self._timestamps, dtype=np.int64)
            )
            np.save(path / "qpos.npy", np.asarray(self._qpos, dtype=np.float64))

    def grab(self) -> bool:
        if not self._open:
            return False
        frame = self._renderer.wait_frame(self._spec.name, self._last_seq, timeout=1.0)
        if frame is None:
            return False
        self._frame, self._last_seq = frame, frame.seq
        with self._lock:
            if self._writer is not None:
                self._writer.write(frame.color_bgr)
                self._timestamps.append(frame.timestamp_ns)
                self._qpos.append(frame.qpos)
                if frame.depth is not None:
                    depth_mm = np.clip(frame.depth * 1000.0, 0, 65535).astype(np.uint16)
                    cv2.imwrite(
                        str(self._dir / "depth" / f"{self._depth_index:06d}.png"),
                        depth_mm,
                    )
                    self._depth_index += 1
        return True

    def get_frame(self) -> CameraFrame:
        if self._frame is None:
            raise RuntimeError("grab() a frame first")
        return CameraFrame(
            self._frame.color_bgr, self._frame.depth, self._frame.timestamp_ns
        )

    def get_intrinsics(self) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int]]:
        return self._spec.K.copy(), np.zeros(5), (self._spec.width, self._spec.height)


class SimCameraPlayback(Camera):
    """A recorded ``.simcam`` directory opened for conversion."""

    def __init__(self, name: str, path: Path):
        self._name = name
        self._path = Path(path)
        self._info = json.loads((self._path / "camera.json").read_text())
        self._timestamps = np.load(self._path / "timestamps.npy")
        self._capture = cv2.VideoCapture(str(self._path / "color.mp4"))
        if not self._capture.isOpened():
            raise RuntimeError(f"Cannot read {self._path / 'color.mp4'}")
        self._index = -1
        self._color: np.ndarray | None = None

    @property
    def name(self) -> str:
        return self._name

    @property
    def serial_number(self) -> str:
        return f"sim:{self._info['name']}"

    @property
    def recording_extension(self) -> str:
        return EXTENSION

    def open(self, enable_depth: bool = False) -> None:
        pass

    def close(self) -> None:
        self._capture.release()

    def start_recording(self, path: Path, *, compression: Optional[str] = None) -> None:
        raise RuntimeError("A recording cannot record")

    def stop_recording(self) -> None:
        pass

    def grab(self) -> bool:
        if self._index + 1 >= len(self._timestamps):
            return False
        ok, color = self._capture.read()
        if not ok:
            return False
        self._index += 1
        self._color = color
        return True

    def get_frame(self) -> CameraFrame:
        depth = None
        depth_path = self._path / "depth" / f"{self._index:06d}.png"
        if depth_path.exists():
            depth = (
                cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED).astype(np.float32)
                / 1000.0
            )
        return CameraFrame(self._color, depth, int(self._timestamps[self._index]))

    def get_intrinsics(self) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int]]:
        return (
            np.asarray(self._info["K"], dtype=float),
            np.zeros(5),
            (self._info["width"], self._info["height"]),
        )

    def get_camera_info(self) -> dict[str, float]:
        K = np.asarray(self._info["K"], dtype=float)
        return {
            "fx": float(K[0, 0]),
            "fy": float(K[1, 1]),
            "cx": float(K[0, 2]),
            "cy": float(K[1, 2]),
            "width": int(self._info["width"]),
            "height": int(self._info["height"]),
        }


def open_recording(name: str, path: Path) -> SimCameraPlayback:
    """Entry point for Raiden's converter (``raiden.camera_formats``: ``simcam``)."""
    return SimCameraPlayback(name, Path(path))
