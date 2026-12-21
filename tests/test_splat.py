"""Splat rooms: reading a room, compositing by depth, and the room's camera."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
from scipy.special import expit

from raiden_sim.render.splat import (
    ROOM_SCHEMA,
    composite,
    read_ply,
    render_in_room,
    room_info,
)
from raiden_sim.world.core import CameraSpec, _add_camera

PROPERTIES = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity"]
PROPERTIES += ["scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]


def _write_ply(path, rows, names=PROPERTIES):
    header = "ply\nformat binary_little_endian 1.0\n"
    header += f"element vertex {len(rows)}\n"
    header += "".join(f"property float {name}\n" for name in names)
    header += "end_header\n"
    path.write_bytes(header.encode() + np.asarray(rows, "<f4").tobytes())


def _write_room(folder, rows, room_from_station, schema=ROOM_SCHEMA):
    _write_ply(folder / "room.ply", rows)
    room = {"schema": schema, "room_from_station": room_from_station.tolist()}
    (folder / "room.json").write_text(json.dumps({**room, "floor_z": -0.142}))


def _red_gaussian(position):
    """A 2 cm red ball. Degree-0 SH colour is 0.5 + C0 * f_dc."""
    dc = (np.array([1.0, 0.0, 0.0]) - 0.5) / 0.28209479177387814
    return [*position, 0, 0, 0, *dc, 8.0, *np.log([0.02] * 3), 2.0, 0, 0, 0]


class RoomFilesTest(unittest.TestCase):
    def test_room_json_needs_its_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write_room(Path(tmp), [_red_gaussian([0, 0, 0])], np.eye(4), "other/1")
            with self.assertRaises(ValueError):
                room_info(tmp)

    def test_stored_parameters_become_gsplat_arguments(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "room.ply"
            _write_ply(path, [_red_gaussian([0.1, 0.2, 0.3]), _red_gaussian([1, 2, 3])])
            gaussians = read_ply(path)
        np.testing.assert_allclose(gaussians["means"], [[0.1, 0.2, 0.3], [1, 2, 3]])
        np.testing.assert_allclose(gaussians["quats"], [[1, 0, 0, 0]] * 2)
        np.testing.assert_allclose(gaussians["scales"], 0.02, rtol=1e-6)
        np.testing.assert_allclose(gaussians["opacities"], expit(8.0))
        self.assertEqual(gaussians["colors"].shape, (2, 1, 3))

    def test_higher_sh_bands_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "room.ply"
            _write_ply(
                path, [[*_red_gaussian([0, 0, 0]), 0]], PROPERTIES + ["f_rest_0"]
            )
            with self.assertRaises(ValueError):
                read_ply(path)


class CompositeTest(unittest.TestCase):
    def test_alpha_depth_and_linear_mixing(self):
        # White station over a black room: transparent, in front, behind the
        # room, and half covering.
        alpha = np.array([[0.0, 1.0, 1.0, 0.5]])
        color = np.full((1, 4, 4), 65535, np.uint16)
        color[..., 3] = np.rint(alpha * 65535)
        depth = np.array([[1e10, 1.0, 2.0, 1.0]], np.float32)
        room = np.zeros((1, 4, 3), np.uint8)
        room_depth = np.full((1, 4), 1.5, np.float32)
        image = composite(color, depth, room, room_depth)
        # Half of white in linear light is sRGB 188, not 128.
        np.testing.assert_array_equal(image[0, :, 0], [0, 255, 0, 188])


class RenderInRoomTest(unittest.TestCase):
    def test_the_room_sees_through_the_simulated_camera(self):
        world_from_camera = np.eye(4)
        world_from_camera[:3, :3] = np.diag([1.0, -1.0, -1.0])  # looking down
        world_from_camera[:3, 3] = [0.1, -0.2, 0.5]
        K = np.array([[40.0, 0, 15.5], [0, 40.0, 11.5], [0, 0, 1]])
        spec = mujoco.MjSpec()
        _add_camera(spec.worldbody, "c", world_from_camera, K, 32, 24)
        model = spec.compile()
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        mujoco.mj_camlight(model, data)
        layers = np.zeros((24, 32, 4), np.uint16), np.full((24, 32), 1e10, np.float32)
        renderer = SimpleNamespace(
            model=model,
            cameras={
                "c": CameraSpec("c", "scene", None, world_from_camera, K, 32, 24, ())
            },
            render_layers=lambda data, names: {"c": layers},
        )
        seen = {}

        def render(pose, intrinsics, size):
            seen.update(pose=pose, K=intrinsics, size=size)
            return np.zeros((24, 32, 3), np.uint8), np.ones((24, 32), np.float32)

        images = render_in_room(renderer, SimpleNamespace(render=render), data)
        np.testing.assert_allclose(seen["pose"], world_from_camera, atol=1e-9)
        np.testing.assert_array_equal(seen["K"], K)
        self.assertEqual(seen["size"], (32, 24))
        self.assertEqual(images["c"].shape, (24, 32, 3))


class SplatRoomTest(unittest.TestCase):
    def test_a_gaussian_lands_where_opencv_projects_it(self):
        try:
            import torch
            from gsplat import rasterization  # noqa: F401
        except ImportError:
            self.skipTest("no gsplat (pip install raiden-sim[splat])")
        if not torch.cuda.is_available():
            self.skipTest("no CUDA GPU")
        from raiden_sim.render.splat import SplatRoom

        # The room is shifted from the station; the camera looks down +z.
        room_from_station = np.eye(4)
        room_from_station[:3, 3] = [5.0, 0.0, 0.0]
        K = np.array([[60.0, 0, 20.0], [0, 60.0, 13.0], [0, 0, 1]])  # off centre
        point = np.array([0.1, -0.05, 1.0])  # in the camera frame
        with tempfile.TemporaryDirectory() as tmp:
            gaussian = _red_gaussian(point + [5.0, 0, 0])
            _write_room(Path(tmp), [gaussian], room_from_station)
            room = SplatRoom(tmp)
        self.assertEqual(room.floor_z, -0.142)
        color, depth = room.render(np.eye(4), K, (48, 32))
        u, v = np.rint((K @ point)[:2] / point[2]).astype(int)
        self.assertGreater(color[v, u, 2], 200)  # BGR: red where OpenCV projects it
        self.assertLess(color[v, u, 1], 60)
        self.assertAlmostEqual(float(depth[v, u]), 1.0, delta=0.02)
        self.assertTrue((color[0, 0] == 255).all() and np.isinf(depth[0, 0]))


if __name__ == "__main__":
    unittest.main()
