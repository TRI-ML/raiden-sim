"""One thread renders every calibrated camera from consistent physics snapshots.

OpenGL contexts belong to the thread that created them, so a single render
thread owns the MuJoCo renderer and publishes frames at the camera rate.
Station code reads them through :class:`raiden_sim.camera.SimCamera`, which
blocks in ``grab()`` like a real camera.

With ``renderer="filament"`` it renders through MuJoCo 4.0's physically
based Filament renderer (:mod:`raiden_sim.render.filament`): real time on a GPU, about
1 s per frame set on a CPU.

With ``renderer="blender"`` the same thread drives a persistent Blender
process instead (:mod:`raiden_sim.render.blender`): each frame set takes seconds, so
cameras run at whatever rate Blender reaches and always show the newest
state.
"""

from __future__ import annotations

import copy
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass

import cv2
import mujoco
import numpy as np

from raiden_sim.physics import Physics
from raiden_sim.world.core import CameraSpec


@dataclass(frozen=True)
class Frame:
    seq: int
    color_bgr: np.ndarray  # H x W x 3 uint8
    depth: np.ndarray | None  # H x W float32 metres
    timestamp_ns: int  # wall clock of the physics state shown
    qpos: np.ndarray  # that state, for offline re-rendering
    state_seq: int = 0  # physics snapshot shown


class RenderService:
    def __init__(
        self,
        physics: Physics,
        cameras: Mapping[str, CameraSpec],
        *,
        fps: float = 30.0,
        depth: bool = False,
        shadows: str = "auto",
        renderer: str = "mujoco",
        blender: dict | None = None,
        filament_device: str = "auto",
    ):
        if shadows not in ("auto", "true", "false"):
            raise ValueError("shadows must be auto, true or false")
        if renderer not in ("mujoco", "filament", "blender"):
            raise ValueError("renderer must be mujoco, filament or blender")
        if renderer != "mujoco" and depth:
            raise ValueError("Depth needs the MuJoCo renderer")
        if renderer != "blender" and (blender or {}).get("room"):
            raise ValueError("A room needs the Blender renderer")
        self.kind = renderer
        self._blender_options = dict(blender or {})
        self._filament_device = filament_device
        self.physics = physics
        self.cameras = dict(cameras)
        self.fps = float(fps)
        self.depth = depth
        # "auto": render shadows unless that keeps the cameras below their rate.
        self.shadows_mode = shadows
        self.shadows = shadows != "false"
        self._slow_frames = 0
        # A private model: hiding wrist-camera bodies must not affect the viewer.
        self.model = copy.copy(physics.model)
        self.data = mujoco.MjData(self.model)
        self._frames: dict[str, Frame] = {}
        self._uploaded: dict[str, np.ndarray] = {}
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self.error: BaseException | None = None
        self.render_ms = 0.0
        self.rendered: tuple[int, int] = (
            0,
            0,
        )  # (snapshot seq, wall ns) of the last frame set
        self._hidden = {
            name: np.array([self.model.geom(g).id for g in spec.hide_geoms], dtype=int)
            for name, spec in self.cameras.items()
        }

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(
            target=self._run, name="sim-render", daemon=True
        )
        self._thread.start()
        if not self._ready.wait(timeout=600 if self.kind == "blender" else 30):
            raise RuntimeError(f"Simulated cameras did not start: {self.error!r}")
        if self.error is not None:
            raise RuntimeError(
                f"Simulated cameras failed to start: {self.error!r}"
            ) from self.error

    def _run(self) -> None:
        if self.kind == "blender":
            self._run_blender()
            return
        renderers: dict[tuple[int, int], mujoco.Renderer] = {}
        filament = None
        try:
            if self.kind == "filament":
                from raiden_sim.render.filament import FilamentCameras

                filament = FilamentCameras(
                    self.model, self.cameras, device=self._filament_device
                )
            for spec in self.cameras.values() if filament is None else ():
                size = (spec.height, spec.width)
                if size not in renderers:
                    renderers[size] = mujoco.Renderer(
                        self.model, height=spec.height, width=spec.width
                    )
            self._ready.set()
            period = 1.0 / self.fps
            deadline = time.monotonic()
            last_seq = 0
            seq = 0
            while not self._stop.is_set():
                snapshot = self.physics.snapshot(newer_than=last_seq, timeout=0.5)
                if snapshot is None or snapshot.seq == last_seq:
                    continue
                last_seq = snapshot.seq
                started = time.perf_counter()
                self.data.qpos[:] = snapshot.qpos
                self.data.mocap_pos[:] = snapshot.mocap_pos
                self.data.mocap_quat[:] = snapshot.mocap_quat
                mujoco.mj_kinematics(self.model, self.data)
                if self.model.nflex:
                    mujoco.mj_flex(self.model, self.data)
                mujoco.mj_camlight(self.model, self.data)
                self._upload_textures(snapshot, renderers.values(), filament)
                seq += 1
                frames = {}
                if filament is not None:
                    images = filament.render(self.data, shadows=self.shadows)
                    frames = {
                        name: Frame(
                            seq,
                            cv2.cvtColor(images[name], cv2.COLOR_RGB2BGR),
                            None,
                            snapshot.wall_ns,
                            snapshot.qpos,
                            snapshot.seq,
                        )
                        for name in self.cameras
                    }
                for name, spec in self.cameras.items() if filament is None else ():
                    renderer = renderers[(spec.height, spec.width)]
                    hidden = self._hidden[name]
                    alpha = self.model.geom_rgba[hidden, 3].copy()
                    self.model.geom_rgba[hidden, 3] = 0.0
                    renderer.update_scene(self.data, camera=name)
                    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = self.shadows
                    rgb = renderer.render()
                    depth = None
                    if self.depth:
                        renderer.enable_depth_rendering()
                        renderer.update_scene(self.data, camera=name)
                        depth = renderer.render().astype(np.float32)
                        renderer.disable_depth_rendering()
                    self.model.geom_rgba[hidden, 3] = alpha
                    frames[name] = Frame(
                        seq,
                        # MuJoCo returns a flipped view; reversing channels on it is a
                        # slow strided copy, so convert a contiguous copy instead.
                        cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR),
                        depth,
                        snapshot.wall_ns,
                        snapshot.qpos,
                        snapshot.seq,
                    )
                self.render_ms = (time.perf_counter() - started) * 1e3
                if self.shadows and self.shadows_mode == "auto" and seq > 5:
                    self._slow_frames = (
                        self._slow_frames + 1 if self.render_ms > 1e3 * period else 0
                    )
                    if self._slow_frames >= 15:
                        self.shadows = False
                        print(
                            f"[sim] cameras took {self.render_ms:.0f} ms per frame set, over "
                            f"{1e3 * period:.0f} ms at {self.fps:g} fps; shadows off "
                            "(--sim-shadows true keeps them at a lower rate)",
                            flush=True,
                        )
                with self._cond:
                    self._frames = frames
                    self.rendered = (snapshot.seq, snapshot.wall_ns)
                    self._cond.notify_all()
                deadline += period
                delay = deadline - time.monotonic()
                if delay > 0:
                    self._stop.wait(delay)
                else:
                    deadline = time.monotonic()
        except BaseException as error:
            self.error = error
            self._ready.set()
        finally:
            for renderer in renderers.values():
                renderer.close()
            if filament is not None:
                filament.close()
            with self._cond:
                self._cond.notify_all()

    def _upload_textures(self, snapshot, renderers, engine=None) -> None:
        """Surface fields (spills) change their texture with the state.

        ``engine``: a renderer holding its own textures (Filament, Blender).
        """
        for name, texture in snapshot.extras.items():
            if self._uploaded.get(name) is texture:
                continue
            if engine is not None:
                engine.set_texture(name, texture)
                self._uploaded[name] = texture
                continue
            tex = self.model.texture(f"{name}/texture").id
            start = self.model.tex_adr[tex]
            # MuJoCo stores 2D textures top row first; the field's row 0 is -y.
            self.model.tex_data[start : start + texture.size] = texture[::-1].reshape(
                -1
            )
            for renderer in renderers:
                mujoco.mjr_uploadTexture(self.model, renderer._mjr_context, tex)
            self._uploaded[name] = texture

    def _run_blender(self) -> None:
        from raiden_sim.render.blender import BlenderRenderer
        from raiden_sim.render.splat import SplatRoom, render_in_room

        options = self._blender_options
        renderer = None
        try:
            world = self.physics.world
            room = SplatRoom(options["room"]) if options.get("room") else None
            renderer = BlenderRenderer(
                self.model,
                self.cameras,
                bundle=options["bundle"],
                robot=options["robot"],
                station=options["station"],
                left_base_body=world.arms["left"].base_body,
                python=options.get("python"),
                samples=options.get("samples"),
                device=options.get("device", "auto"),
                layers=room is not None,
                floor_z=room.floor_z if room else None,
            )
            info = renderer.info
            print(
                f"[sim] Blender {info['blender']} on {info['device']}: "
                f"{info['geoms']} meshes, {info['deformables']} deformables and "
                f"{info['fields']} fields ready in {info['setup_s']:.1f} s",
                flush=True,
            )
            self._ready.set()
            last_seq, seq = 0, 0
            while not self._stop.is_set():
                snapshot = self.physics.snapshot(newer_than=last_seq, timeout=0.5)
                if snapshot is None or snapshot.seq == last_seq:
                    continue
                last_seq = snapshot.seq
                started = time.perf_counter()
                self.data.qpos[:] = snapshot.qpos
                self.data.mocap_pos[:] = snapshot.mocap_pos
                self.data.mocap_quat[:] = snapshot.mocap_quat
                mujoco.mj_kinematics(self.model, self.data)
                if self.model.nflex:
                    mujoco.mj_flex(self.model, self.data)
                mujoco.mj_camlight(self.model, self.data)
                self._upload_textures(snapshot, (), renderer)
                if room is None:
                    images = renderer.render(self.data)
                else:
                    images = render_in_room(renderer, room, self.data)
                seq += 1
                frames = {
                    name: Frame(
                        seq,
                        images[name],
                        None,
                        snapshot.wall_ns,
                        snapshot.qpos,
                        snapshot.seq,
                    )
                    for name in self.cameras
                }
                self.render_ms = (time.perf_counter() - started) * 1e3
                with self._cond:
                    self._frames = frames
                    self.rendered = (snapshot.seq, snapshot.wall_ns)
                    self._cond.notify_all()
        except BaseException as error:
            self.error = error
            self._ready.set()
        finally:
            if renderer is not None:
                renderer.close()
            with self._cond:
                self._cond.notify_all()

    def wait_frame(self, name: str, after: int, timeout: float = 1.0) -> Frame | None:
        """Block until camera ``name`` has a frame newer than ``after``."""
        with self._cond:
            self._cond.wait_for(
                lambda: (
                    self._stop.is_set()
                    or self.error is not None
                    or (name in self._frames and self._frames[name].seq > after)
                ),
                timeout=timeout,
            )
            frame = self._frames.get(name)
            return frame if frame is not None and frame.seq > after else None

    def wait_rendered(self, seq: int, timeout: float = 30.0) -> tuple[int, int] | None:
        """Block until every camera shows physics snapshot ``seq`` or a later one."""
        with self._cond:
            self._cond.wait_for(
                lambda: (
                    self._stop.is_set()
                    or self.error is not None
                    or self.rendered[0] >= seq
                ),
                timeout=timeout,
            )
            if self.error is not None:
                raise RuntimeError(f"Simulated cameras failed: {self.error!r}")
            return self.rendered if self.rendered[0] >= seq else None

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        self._thread = None
