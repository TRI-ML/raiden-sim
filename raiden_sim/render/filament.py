"""The calibrated cameras through MuJoCo 4.0's Filament renderer (physically based).

Between MuJoCo's classic renderer and Blender: image-based lighting, PBR
materials, soft shadows and tone mapping at rasteriser speed. It draws exactly
what the classic renderer draws (flexes and surface fields included): faster
than Blender, which stays the reference.

Filament has OpenGL, Vulkan and Metal backends and no CPU rasteriser of its
own. ``device="cpu"`` points the Vulkan loader at Mesa's lavapipe, which gives
the same pixels as a GPU at about 30x the time (four 640 x 480 cameras: 31 ms
on an A6000, 1.06 s on lavapipe).

Two MuJoCo 4.0.0 workarounds: its Filament helper imports
``collections.abc.Buffer`` (Python 3.12), and its MjvGLCamera conversion drops
``frustum_center`` and ``frustum_width``, i.e. the horizontal principal point;
cameras here are built as ``mjrf.Camera`` directly.
"""

from __future__ import annotations

import abc
import collections.abc
import glob
import os
import platform
from collections.abc import Mapping

import mujoco
import numpy as np

from raiden_sim.world.core import CameraSpec

DEVICES = ("auto", "gpu", "cpu")
_LAVAPIPE = (
    "/usr/share/vulkan/icd.d/lvp_icd.*.json",
    "/etc/vulkan/icd.d/lvp_icd.*.json",
)


def _import_filament():
    if not hasattr(collections.abc, "Buffer"):  # Python < 3.12
        # Only used in isinstance checks on the arrays we pass, which are numpy's.
        collections.abc.Buffer = abc.ABCMeta(
            "Buffer",
            (),
            {
                "__subclasshook__": classmethod(
                    lambda cls, other: (
                        hasattr(other, "__buffer__")
                        or hasattr(other, "__array_interface__")
                        or other in (bytes, bytearray, memoryview)
                    )
                )
            },
        )
    import mujoco.studio._studio  # noqa: F401  registers the filament: material assets
    from mujoco import mjrf
    from mujoco.rendering.filament import model_scene, renderer

    return mjrf, model_scene, renderer


def lavapipe_icd() -> str | None:
    """Mesa's CPU Vulkan driver manifest (Ubuntu: mesa-vulkan-drivers), if installed."""
    for pattern in _LAVAPIPE:
        found = sorted(glob.glob(pattern))
        native = [path for path in found if platform.machine() in path]
        if found:
            return (native or found)[0]
    return None


class FilamentCameras:
    """Renders every camera of a world; owns a Filament context, so one thread only."""

    def __init__(
        self,
        model: mujoco.MjModel,
        cameras: Mapping[str, CameraSpec],
        *,
        device: str = "auto",
    ):
        if device not in DEVICES:
            raise ValueError(f"device must be one of {', '.join(DEVICES)}")
        mjrf, model_scene, renderer = _import_filament()
        self._mjrf, self._View = mjrf, renderer.View
        api = mjrf.GraphicsApi.GRAPHICS_API_DEFAULT
        if device == "cpu":
            icd = lavapipe_icd()
            if icd is None:
                raise RuntimeError(
                    "No CPU Vulkan driver: install Mesa's lavapipe (mesa-vulkan-drivers)"
                )
            # Read when the Vulkan instance is created, i.e. by the context below.
            os.environ["VK_ICD_FILENAMES"] = icd
            api = mjrf.GraphicsApi.GRAPHICS_API_VULKAN
        self.model = model
        self.cameras = dict(cameras)
        self._context = mjrf.Context(mjrf.ContextConfig(graphics_api=api))
        self._renderer = renderer.Renderer(self._context)
        self._scene = model_scene.ModelScene(
            self._context, model, self._renderer.scene("cameras")
        )
        self._pixels = {}
        for name, spec in self.cameras.items():
            self._pixels[name] = np.zeros((spec.height, spec.width, 3), np.uint8)
            self._renderer.target(name, self._pixels[name])
        self._camera_ids = {name: model.camera(name).id for name in self.cameras}
        self._hidden = {
            name: [
                r
                for g in spec.hide_geoms
                if (r := self._renderable(model.geom(g).id)) is not None
            ]
            for name, spec in self.cameras.items()
        }
        self._textures = {}

    def _renderable(self, geom: int):
        return self._scene.get_renderable(mujoco.mjtObj.mjOBJ_GEOM, geom)

    def set_texture(self, name: str, rgba: np.ndarray) -> None:
        """Replace field ``name``'s texture (H x W x 4, rows from -y to +y of its support)."""
        mjrf = self._mjrf
        height, width = rgba.shape[:2]
        if name not in self._textures:
            texture = self._context.create_texture(
                mjrf.TextureConfig(
                    width=width,
                    height=height,
                    format=mjrf.PixelFormat.PIXEL_FORMAT_RGBA8,
                    color_space=mjrf.ColorSpace.COLORSPACE_SRGB,
                    sampler_type=mjrf.SamplerType.TEXTURE_2D,
                )
            )
            decal = self._renderable(self.model.geom(f"{name}/decal").id)
            self._textures[name] = (decal, texture)
        data = mjrf.TextureData()
        # Same row order as MuJoCo's tex_data, which stores the top row first.
        data.set_image(np.ascontiguousarray(rgba[::-1]).tobytes())
        self._textures[name][1].upload(data)

    def _apply_textures(self) -> None:
        # ModelScene.update() restores every material from the model.
        for decal, texture in self._textures.values():
            material = decal.get_material()
            material.color_texture = texture
            decal.set_material(material)

    def _camera(self, data: mujoco.MjData, camera_id: int):
        view = mujoco.MjvCamera()
        view.type = mujoco.mjtCamera.mjCAMERA_FIXED
        view.fixedcamid = camera_id
        gl = mujoco.mjv_camera2GLCamera(self.model, data, view)
        return self._mjrf.Camera(
            pos=np.asarray(gl.pos, np.float32),
            forward=np.asarray(gl.forward, np.float32),
            up=np.asarray(gl.up, np.float32),
            frustum_center=gl.frustum_center,
            frustum_width=gl.frustum_width,
            frustum_bottom=gl.frustum_bottom,
            frustum_top=gl.frustum_top,
            frustum_near=gl.frustum_near,
            frustum_far=gl.frustum_far,
        )

    def render(
        self, data: mujoco.MjData, *, shadows: bool = True
    ) -> dict[str, np.ndarray]:
        """RGB images of ``data`` (kinematics, flexes and camlights already computed)."""
        self._scene.update(data)
        self._apply_textures()
        scene = self._scene.scene
        images = {}
        # Filament reads back one target per render call.
        for name, camera_id in self._camera_ids.items():
            for renderable in self._hidden[name]:
                scene.remove_renderable(renderable)
            try:
                self._renderer.render(
                    [
                        self._View(
                            scene="cameras",
                            target=name,
                            camera=self._camera(data, camera_id),
                            shadows=shadows,
                        )
                    ]
                )
            finally:
                for renderable in self._hidden[name]:
                    scene.add_renderable(renderable)
            images[name] = self._pixels[name].copy()
        return images

    def close(self) -> None:
        self._scene = self._renderer = self._context = None
        self._textures.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
