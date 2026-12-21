"""A Gaussian-splat room around the simulated station.

A room is a splat of a real lab with its own station removed. Its folder holds
``room.ply`` (the splat, SH degree 0) and ``room.json``: ``room_from_station``
places it in the station frame (the simulation's world frame), ``floor_z`` is
the height of its floor there, and ``source`` says where it came from.

:class:`SplatRoom` renders it from the simulated cameras with gsplat, and
:func:`composite` lays a :class:`~raiden_sim.render.blender.BlenderRenderer`'s layers
(``layers=True``) over it by depth; :func:`render_in_room` does both for a
state. gsplat needs PyTorch with CUDA, so rooms need Linux and an NVIDIA GPU
(``pip install raiden-sim[splat]``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from scipy.special import expit

from raiden_sim.render.gltf import srgb_to_linear

if TYPE_CHECKING:
    import mujoco

    from raiden_sim.render.blender import BlenderRenderer

ROOM_SCHEMA = "raiden_sim.room/1"
MARGIN_M = 0.025  # the room hides the station only where it is this much nearer
OPAQUE = 0.97  # room pixels covered less than this have no reliable depth
# MuJoCo cameras look down -z with +y up; OpenCV's down +z with +y down.
MUJOCO_TO_OPENCV = np.diag([1.0, -1.0, -1.0])


def read_ply(path: str | Path) -> dict[str, np.ndarray]:
    """A splat PLY (float properties, SH degree 0) as gsplat's Gaussian arguments."""
    with open(path, "rb") as stream:
        header = []
        for line in stream:
            if line.strip() == b"end_header":
                break
            header.append(line.decode("ascii").split())
        else:
            raise ValueError(f"{path}: no end_header")
        offset = stream.tell()
    if ["format", "binary_little_endian", "1.0"] not in header:
        raise ValueError(f"{path}: expected a binary little-endian PLY")
    properties = [words for words in header if words[0] == "property"]
    if any(words[1] != "float" for words in properties):
        raise ValueError(f"{path}: expected float properties only")
    names = [words[2] for words in properties]
    if any(name.startswith("f_rest_") for name in names):
        raise ValueError(f"{path}: only SH degree 0 splats are supported")
    element = next(words for words in header if words[:2] == ["element", "vertex"])
    dtype = [(name, "<f4") for name in names]
    shape = (int(element[2]),)
    vertices = np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=shape)

    def columns(*names):
        return np.stack([vertices[name] for name in names], axis=1)

    quats = columns("rot_0", "rot_1", "rot_2", "rot_3")
    return {
        "means": columns("x", "y", "z"),
        "quats": quats / np.linalg.norm(quats, axis=1, keepdims=True),
        "scales": np.exp(columns("scale_0", "scale_1", "scale_2")),
        "opacities": expit(np.asarray(vertices["opacity"])),
        "colors": columns("f_dc_0", "f_dc_1", "f_dc_2")[:, None],  # SH degree 0
    }


def room_info(folder: str | Path) -> dict:
    """A room folder's ``room.json``."""
    info = json.loads((Path(folder) / "room.json").read_text())
    if info.get("schema") != ROOM_SCHEMA:
        raise ValueError(f"{folder}: room.json is not {ROOM_SCHEMA}")
    return info


class SplatRoom:
    """A room folder's splat on the GPU, rendered from simulated cameras."""

    def __init__(self, folder: str | Path, device: str = "cuda"):
        import torch

        info = room_info(folder)
        self.room_from_station = np.asarray(info["room_from_station"], dtype=float)
        self.floor_z = float(info["floor_z"])
        self.device = device
        self._gaussians = {
            key: torch.as_tensor(value, device=device)
            for key, value in read_ply(Path(folder) / "room.ply").items()
        }

    def render(self, world_from_camera, K, size) -> tuple[np.ndarray, np.ndarray]:
        """What an OpenCV camera with ``K`` at ``size`` (W, H) sees of the room.

        Colour is H x W x 3 uint8 BGR, white where the capture saw nothing.
        Depth is H x W float32 metres along the camera axis, inf where the
        room is not opaque.
        """
        import torch
        from gsplat import rasterization

        width, height = size
        K = np.array(K, dtype=float)
        K[:2, 2] += 0.5  # gsplat puts pixel centres at +0.5, OpenCV on integers
        camera_from_room = np.linalg.inv(self.room_from_station @ world_from_camera)

        def batch(array):
            return torch.as_tensor(array, dtype=torch.float32, device=self.device)[None]

        with torch.inference_mode():
            image, alpha, _ = rasterization(
                **self._gaussians,
                viewmats=batch(camera_from_room),
                Ks=batch(K),
                width=width,
                height=height,
                sh_degree=0,
                near_plane=0.03,
                far_plane=100.0,
                packed=True,
                render_mode="RGB+ED",
            )
        image, alpha = image[0].cpu().numpy(), alpha[0].cpu().numpy()
        rgb = np.clip(image[..., :3] + 1 - alpha, 0, 1)
        depth = np.where(alpha[..., 0] >= OPAQUE, image[..., 3], np.inf)
        bgr = np.rint(rgb[..., ::-1] * 255).astype(np.uint8)
        return bgr, depth.astype(np.float32)


def composite(color, depth, room_color, room_depth, margin=MARGIN_M) -> np.ndarray:
    """One camera's station layers over its view of the room, as BGR uint8.

    ``color`` and ``depth`` come from :meth:`BlenderRenderer.render_layers`,
    ``room_color`` and ``room_depth`` from :meth:`SplatRoom.render`. The
    station covers the room by its alpha, except where the room is nearer by
    more than ``margin``. Colours mix in linear light.
    """
    nearer = room_depth < depth - margin
    alpha = np.where(nearer, 0.0, color[..., 3] / 65535)[..., None]
    station = srgb_to_linear(color[..., :3] / 65535)
    room = srgb_to_linear(room_color / 255)
    mixed = _linear_to_srgb(station * alpha + room * (1 - alpha))
    return np.rint(mixed * 255).astype(np.uint8)


def render_in_room(
    renderer: BlenderRenderer, room: SplatRoom, data: mujoco.MjData, names=None
) -> dict[str, np.ndarray]:
    """A state's camera images in ``room``, BGR uint8 like ``renderer.render``.

    ``renderer`` is made with ``layers=True, floor_z=room.floor_z``. Prepare
    ``data`` as for its ``render``.
    """
    images = {}
    for name, (color, depth) in renderer.render_layers(data, names).items():
        spec = renderer.cameras[name]
        camera = renderer.model.camera(name).id
        rotation = data.cam_xmat[camera].reshape(3, 3)
        world_from_camera = np.eye(4)
        world_from_camera[:3, :3] = rotation @ MUJOCO_TO_OPENCV
        world_from_camera[:3, 3] = data.cam_xpos[camera]
        view = room.render(world_from_camera, spec.K, (spec.width, spec.height))
        images[name] = composite(color, depth, *view)
    return images


def _linear_to_srgb(linear):
    curve = 1.055 * linear ** (1 / 2.4) - 0.055
    return np.where(linear <= 0.0031308, linear * 12.92, curve)
