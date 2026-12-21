"""Filament's cameras match the OpenCV model and show field textures."""

import unittest

import mujoco
import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation

from raiden_sim.world.core import CameraSpec, _add_camera


def _cameras(model, spec_by_name, **options):
    from raiden_sim.render.filament import FilamentCameras

    try:
        return FilamentCameras(model, spec_by_name, **options)
    except Exception as error:  # no GPU, no lavapipe, no display stack
        raise unittest.SkipTest(f"No Filament context: {error}") from None


class FilamentCameraTest(unittest.TestCase):
    def test_rendered_points_land_where_opencv_projects_them(self):
        W, H = 320, 180
        K = np.array([[186.0, 0, 150.6], [0, 186.0, 96.3], [0, 0, 1]])  # off centre
        world_from_camera = np.eye(4)
        world_from_camera[:3, :3] = Rotation.from_euler(
            "xyz", [170, 12, -25], degrees=True
        ).as_matrix()
        world_from_camera[:3, 3] = [0.2, -0.1, 1.1]
        points = ([0.06, -0.04, 0.7], [-0.15, 0.08, 0.9], [0.0, 0.0, 0.6])
        spec = mujoco.MjSpec()
        spec.worldbody.add_light(
            pos=world_from_camera[:3, 3], dir=world_from_camera[:3, 2]
        )
        for local in points:
            spec.worldbody.add_geom(
                type=mujoco.mjtGeom.mjGEOM_SPHERE,
                size=(0.006, 0, 0),
                pos=(world_from_camera @ np.array([*local, 1.0]))[:3],
                rgba=(1, 0, 0, 1),
            )
        _add_camera(spec.worldbody, "c", world_from_camera, K, W, H)
        model = spec.compile()
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        camera = CameraSpec("c", "scene", None, world_from_camera, K, W, H, ())
        with _cameras(model, {"c": camera}) as cameras:
            image = cameras.render(data)["c"].astype(float)
        red = np.clip(image[..., 0] - image[..., 1], 0, None)
        labels, count = ndimage.label(red > 0.3 * red.max())
        found = ndimage.center_of_mass(red, labels, range(1, count + 1))
        for local in points:
            u, v = (K @ np.asarray(local))[:2] / local[2]
            error = min(np.hypot(c[1] - u, c[0] - v) for c in found)
            self.assertLess(error, 0.35, (local, found))

    def test_field_texture_replaces_the_decal(self):
        W, H = 64, 64
        K = np.array([[80.0, 0, 31.5], [0, 80.0, 31.5], [0, 0, 1]])
        world_from_camera = np.eye(4)
        world_from_camera[:3, :3] = np.diag([1.0, -1.0, -1.0])  # looking down
        world_from_camera[:3, 3] = [0, 0, 0.5]
        spec = mujoco.MjSpec()
        spec.worldbody.add_light(pos=(0, 0, 1), dir=(0, 0, -1))
        texture = spec.add_texture(
            name="f/texture",
            type=mujoco.mjtTexture.mjTEXTURE_2D,
            width=2,
            height=2,
            nchannel=4,
        )
        texture.data = bytes([255] * 16)
        material = spec.add_material(name="f/material")
        material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "f/texture"
        spec.worldbody.add_geom(
            name="f/decal",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(0.2, 0.2, 0.001),
            material="f/material",
        )
        _add_camera(spec.worldbody, "c", world_from_camera, K, W, H)
        model = spec.compile()
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        camera = CameraSpec("c", "scene", None, world_from_camera, K, W, H, ())
        with _cameras(model, {"c": camera}) as cameras:
            before = cameras.render(data)["c"].astype(float)
            field = np.zeros((8, 8, 4), np.uint8)
            field[..., 3] = 255
            field[4:, :, 2] = 255  # +y half blue, -y half black
            cameras.set_texture("f", field)
            after = cameras.render(data)["c"].astype(float)
        self.assertGreater(
            before[H // 2 - 8 : H // 2 + 8, W // 2 - 8 : W // 2 + 8].mean(), 60
        )
        # The camera's image rows run along -y of the world.
        top, bottom = after[: H // 2 - 6, 8:-8], after[H // 2 + 6 :, 8:-8]
        self.assertGreater(top[..., 2].mean(), 3 * max(1.0, top[..., 0].mean()))
        self.assertLess(bottom[..., 2].mean(), 0.5 * top[..., 2].mean())


if __name__ == "__main__":
    unittest.main()
