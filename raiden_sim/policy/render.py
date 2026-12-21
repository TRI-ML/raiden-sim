"""The episode's cameras: Blender with the look and the room, or Filament / MuJoCo without."""

from __future__ import annotations

import dataclasses

import cv2
import mujoco
import numpy as np


def prepare(model, data) -> None:
    """Kinematics, flexes and camera poses for rendering ``data``."""
    mujoco.mj_kinematics(model, data)
    if model.nflex:
        mujoco.mj_flex(model, data)
    mujoco.mj_camlight(model, data)


class _Cameras:
    def __init__(self, world, names):
        self.world, self.names = world, list(names)
        self.fields: dict = {}

    def start(self, fields: dict) -> None:
        """A new episode, with its surface fields (their textures change with the state)."""
        self.fields = fields

    def render(self, data) -> dict[str, np.ndarray]:
        """RGB uint8 frames of every camera at the cameras' size."""
        raise NotImplementedError

    def right_eyes(self, data, baselines: dict) -> dict[str, np.ndarray]:
        """Each named camera's right stereo view: moved ``baselines[name]`` (m) along its x.

        Rendered like the frames, raw orientation. The cameras' exposure state
        stays as the frames left it.
        """
        m = self.world.model
        saved = {}
        for name, baseline in baselines.items():
            cam = m.camera(name).id
            saved[cam] = m.cam_pos[cam].copy()
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, m.cam_quat[cam])
            m.cam_pos[cam] = saved[cam] + R.reshape(3, 3)[:, 0] * float(baseline)
        state = self._exposure()
        try:
            out = self.render(data)
        finally:
            for cam, pos in saved.items():
                m.cam_pos[cam] = pos
            self._exposure(state)
        return {n: out[n] for n in baselines if n in out}

    def _exposure(self, state=None):
        return None

    def close(self) -> None:
        pass


class BlenderCameras(_Cameras):
    """Cycles draws the station in layers over the station's splat room, then the camera look.

    Blender renders at ``scale`` of the cameras' size; its layers are resized
    to full size and laid over the room (rendered at full size) in linear
    light, and the composite goes through :class:`raiden_sim.policy.look.CameraLook`.
    """

    def __init__(
        self,
        world,
        bundle,
        names,
        look: dict,
        task: str,
        station: str,
        room: str,
        *,
        scale: float = 0.35,
        samples: int = 16,
        threads: int = 8,
    ):
        from pathlib import Path

        from raiden_sim.policy import look as camera_look
        from raiden_sim.render.blender import BlenderRenderer, load_profile
        from raiden_sim.render.gltf import load_appearance
        from raiden_sim.render.splat import SplatRoom

        super().__init__(world, names)
        cams = {}
        for n in self.names:
            spec = world.cameras[n]
            K = np.asarray(spec.K, float).copy()
            K[:2] *= scale
            cams[n] = dataclasses.replace(
                spec,
                K=K,
                width=int(round(spec.width * scale)),
                height=int(round(spec.height * scale)),
            )
        bundle.file(f"rooms/{room}/room.json")
        self.room = SplatRoom(Path(bundle.file(f"rooms/{room}/room.ply")).parent)
        profile = camera_look.blender_profile(
            load_profile(bundle, world.task.station), look, station
        )
        cycles = dict(profile["cycles"])
        cycles.update(threads=threads, instance_meshes=True, denoising_use_gpu=True)
        robot = world.provenance["robot"]["id"]
        appearance = camera_look.robot_appearance(
            look, station, load_appearance(bundle, robot)
        )
        self.finray = None
        gripper = world.task.gripper
        if gripper.get("finray_visual") or gripper.get("finray_segments"):
            from raiden_sim.world.finray import FinrayVisual

            self.finray = FinrayVisual(world.model, world, gripper)
        self.blender = BlenderRenderer(
            world.model,
            cams,
            bundle=bundle,
            robot=robot,
            station=world.task.station,
            left_base_body=world.arms["left"].base_body,
            profile={**profile, "cycles": cycles},
            appearance=appearance,
            samples=samples,
            device="gpu",
            finray=self.finray,
            layers=True,
            floor_z=self.room.floor_z,
        )
        self.look = camera_look.CameraLook(look, task, station)
        self._mix = camera_look.room_mix

    def start(self, fields: dict) -> None:
        super().start(fields)
        self.look.reset()

    def _exposure(self, state=None):
        if state is None:
            return dict(self.look.exposure)
        self.look.exposure = state

    def render(self, data) -> dict[str, np.ndarray]:
        from raiden_sim.render.splat import MARGIN_M, MUJOCO_TO_OPENCV

        world, m = self.world, self.world.model
        prepare(m, data)
        for name, state in self.fields.items():
            self.blender.set_texture(name, state.texture())
        if (
            self.finray is not None
        ):  # each finger's squeeze (N): how far the fingers give
            self.finray.squeeze = {
                s: abs(float(data.actuator_force[world.arms[s].actuators[6]])) / 2
                for s in ("left", "right")
            }
        size = (world.cameras[self.names[0]].width, world.cameras[self.names[0]].height)
        W, H = size
        images = {}
        for name, (color, depth) in self.blender.render_layers(data).items():
            cam = m.camera(name).id
            world_from_camera = np.eye(4)
            world_from_camera[:3, :3] = (
                data.cam_xmat[cam].reshape(3, 3) @ MUJOCO_TO_OPENCV
            )
            world_from_camera[:3, 3] = data.cam_xpos[cam]
            room_bgr, room_depth = self.room.render(
                world_from_camera, world.cameras[name].K, (W, H)
            )
            alpha = cv2.resize(color[..., 3].astype(np.float32) / 65535, (W, H))
            depth = cv2.resize(depth, (W, H), interpolation=cv2.INTER_NEAREST)
            alpha = np.where(room_depth < depth - MARGIN_M, 0.0, alpha).astype(
                np.float32
            )
            rgb16 = cv2.resize(
                color[..., 2::-1], (W, H), interpolation=cv2.INTER_LINEAR
            )
            station_rgb = np.clip(np.rint(rgb16 / 257.0), 0, 255).astype(np.uint8)
            room_rgb = np.ascontiguousarray(room_bgr[..., ::-1])
            images[name] = self._mix(station_rgb, alpha, room_rgb)
        return self.look.apply(images, float(data.time))

    def close(self) -> None:
        self.blender.close()


class PlainCameras(_Cameras):
    """Filament (MuJoCo's PBR renderer) or MuJoCo's OpenGL renderer, without the look."""

    def __init__(self, world, names, kind: str = "filament"):
        super().__init__(world, names)
        self.kind = kind
        specs = {n: world.cameras[n] for n in self.names}
        if kind == "filament":
            from raiden_sim.render.filament import FilamentCameras

            self.engine = FilamentCameras(world.model, specs)
        else:
            spec = specs[self.names[0]]
            self.engine = mujoco.Renderer(
                world.model, height=spec.height, width=spec.width
            )
            self.hidden = {
                n: np.array([world.model.geom(g).id for g in s.hide_geoms], dtype=int)
                for n, s in specs.items()
            }
        self._uploaded: dict = {}

    def render(self, data) -> dict[str, np.ndarray]:
        m = self.world.model
        prepare(m, data)
        if self.kind == "filament":
            for name, state in self.fields.items():
                self.engine.set_texture(name, state.texture())
            return dict(self.engine.render(data))
        for name, state in self.fields.items():
            texture = state.texture()
            tex = m.texture(f"{name}/texture").id
            start = m.tex_adr[tex]
            # MuJoCo stores 2D textures top row first; the field's row 0 is -y.
            m.tex_data[start : start + texture.size] = texture[::-1].reshape(-1)
            mujoco.mjr_uploadTexture(m, self.engine._mjr_context, tex)
        images = {}
        for name in self.names:
            hidden = self.hidden[name]
            alpha = m.geom_rgba[hidden, 3].copy()
            m.geom_rgba[hidden, 3] = 0.0
            self.engine.update_scene(data, camera=name)
            images[name] = np.ascontiguousarray(self.engine.render())
            m.geom_rgba[hidden, 3] = alpha
        return images

    def close(self) -> None:
        self.engine.close()
