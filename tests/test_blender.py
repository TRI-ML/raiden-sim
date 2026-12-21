"""Blender draws what the MuJoCo cameras draw: skins that follow their flex, field textures."""

import os
import tempfile
import unittest
from pathlib import Path

import mujoco
import numpy as np

from raiden_sim.world.core import CameraSpec, _add_camera

from ._common import bundle, need_bundle

# A white sky and no lamps: surfaces show their own colour, image rows run
# along -y of the world for the camera looking straight down.
PROFILE = {
    "cycles": {
        "samples": 4,
        "max_bounces": 2,
        "diffuse_bounces": 2,
        "glossy_bounces": 2,
        "transmission_bounces": 2,
        "sample_clamp_indirect": 10.0,
        "blur_glossy": 1.0,
        "denoiser": "OPENIMAGEDENOISE",
    },
    "film": {"view_transform": "Standard", "look": "None", "exposure": 0.0},
    "lighting": {
        "frame": "left_arm_base",
        "world_color": [1.0, 1.0, 1.0, 1.0],
        "world_strength": 1.0,
        "light_color": [1.0, 1.0, 1.0],
        "target": [0.0, 0.0, 0.0],
        "lights": [],
    },
}


def _python() -> str:
    from raiden_sim.render.blender import default_python

    python = os.environ.get("RAIDEN_SIM_BLENDER_PYTHON") or default_python()
    if not Path(python).exists():
        raise unittest.SkipTest("no Blender Python (raiden-sim blender-setup)")
    return str(python)


def _top_camera(spec, W, H, f):
    world_from_camera = np.eye(4)
    world_from_camera[:3, :3] = np.diag([1.0, -1.0, -1.0])  # looking down
    world_from_camera[:3, 3] = [0, 0, 0.5]
    K = np.array([[f, 0, (W - 1) / 2], [0, f, (H - 1) / 2], [0, 0, 1]])
    _add_camera(spec.worldbody, "c", world_from_camera, K, W, H)
    return CameraSpec("c", "scene", None, world_from_camera, K, W, H, ()), K


def _renderer(model, camera, **options):
    from raiden_sim.render.blender import BlenderRenderer

    return BlenderRenderer(
        model,
        {"c": camera},
        profile=PROFILE,
        appearance={},
        python=_python(),
        **options,
    )


class BlenderSkinTest(unittest.TestCase):
    def test_a_deformed_flex_moves_its_skin(self):
        from raiden_sim.live.viewer import skin_mesh
        from raiden_sim.world.objects import _add_skin, _attach_flex

        # A 10 x 10 x 4 cm trilinear pad (collision only) drawn by a box skin.
        xml = """<mujoco><worldbody>
<flexcomp name="pad" type="grid" dim="3" count="3 3 2" spacing="0.05 0.05 0.04"
  pos="0 0 0.02" dof="trilinear" cellcount="2 2 1" mass="0.05" radius="0.001" group="3">
  <elasticity young="1e4" poisson="0.2" damping="0.001"/>
</flexcomp></worldbody></mujoco>"""
        import trimesh

        # Subdivided, so every lattice node carries some of the box's vertices.
        box = trimesh.creation.box(extents=(0.1, 0.1, 0.04)).subdivide().subdivide()
        box.apply_translation((0, 0, 0.02))
        spec = mujoco.MjSpec()
        _attach_flex(spec, xml, "pad/")
        with tempfile.TemporaryDirectory() as tmp:
            obj = Path(tmp) / "box.obj"
            box.export(obj)
            _add_skin(
                spec,
                "pad",
                xml,
                obj,
                np.zeros(3),
                np.array([1.0, 0, 0, 0]),
                np.ones(3),
                None,
            )
        next(s for s in spec.skins if s.name == "pad/skin").rgba = [1.0, 0.0, 0.0, 1.0]
        W, H = 96, 64
        camera, K = _top_camera(spec, W, H, 100.0)
        model = spec.compile()
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        rest_x = data.xpos[:, 0].copy()
        skin = skin_mesh(model, 0)

        def silhouette(image):
            red = (image[..., 2].astype(int) - image[..., 1]) > 100
            cols = np.flatnonzero(red.any(0))
            return cols.min(), cols.max()

        def expected(data):
            vertices = skin.vertices(data)  # what MuJoCo's renderers draw
            u = K[0, 0] * vertices[:, 0] / (0.5 - vertices[:, 2]) + K[0, 2]
            return u.min(), u.max()

        with _renderer(model, camera) as renderer:
            images = []
            for stretch in (0.0, 0.03):
                data.qpos[:] = 0
                for joint in range(model.njnt):  # the +x half of the lattice
                    body = model.jnt_bodyid[joint]
                    if model.jnt_axis[joint, 0] > 0.5 and rest_x[body] > 0.01:
                        data.qpos[model.jnt_qposadr[joint]] = stretch
                mujoco.mj_kinematics(model, data)
                mujoco.mj_camlight(model, data)
                images.append(renderer.render(data)["c"])
                lo, hi = silhouette(images[-1])
                u_lo, u_hi = expected(data)
                # Pixel centres: the silhouette spans the projected skin to a pixel.
                self.assertAlmostEqual(lo, u_lo, delta=1.0)
                self.assertAlmostEqual(hi, u_hi, delta=1.0)
        moved = silhouette(images[1])[1] - silhouette(images[0])[1]
        self.assertGreater(moved, 4)  # 3 cm at 100 px per 0.46 m: about 6 px


class BlenderFieldTest(unittest.TestCase):
    def test_a_field_texture_change_shows_up_in_the_render(self):
        spec = mujoco.MjSpec()
        texture = spec.add_texture(
            name="f/texture", type=mujoco.mjtTexture.mjTEXTURE_2D,
            width=8, height=8, nchannel=4,
        )  # fmt: skip
        texture.data = bytes([255] * 8 * 8 * 4)
        material = spec.add_material(name="f/material")
        material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "f/texture"
        spec.worldbody.add_geom(
            name="f/decal",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(0.2, 0.2, 0.001),
            material="f/material",
        )
        W, H = 64, 64
        camera, _ = _top_camera(spec, W, H, 80.0)
        model = spec.compile()
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        field = np.zeros((8, 8, 4), np.uint8)
        field[..., 3] = 255
        field[4:, :, 2] = 255  # +y half blue, -y half black
        swapped = field[::-1].copy()
        with _renderer(model, camera) as renderer:
            self.assertEqual(renderer.info["fields"], 1)
            before = renderer.render(data)["c"].astype(float)
            renderer.set_texture("f", field)
            after = renderer.render(data)["c"].astype(float)
            renderer.set_texture("f", swapped)
            again = renderer.render(data)["c"].astype(float)
            with self.assertRaises(ValueError):
                renderer.set_texture("f", field[:4])
        # The model's own texture (white) until the field sends one.
        self.assertGreater(before[16:48, 16:48].mean(), 200)
        for image, blue_on_top in ((after, True), (again, False)):
            top, bottom = image[: H // 2 - 4, 4:-4], image[H // 2 + 4 :, 4:-4]
            blue, dark = (top, bottom) if blue_on_top else (bottom, top)
            # Fields send RGBA; Blender writes BGR like the other renderers.
            # Black shows the white sky's 4% specular reflection (about 57).
            self.assertGreater(blue[..., 0].mean(), 200)
            self.assertLess(blue[..., 2].mean(), 100)
            self.assertLess(dark.mean(), 100)


class BlenderLayersTest(unittest.TestCase):
    def test_alpha_depth_and_shadow_floor(self):
        # A 10 cm box under the left half of a camera 0.5 m above the floor.
        spec = mujoco.MjSpec()
        spec.worldbody.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(0.15, 0.3, 0.05),
            pos=(-0.15, 0, 0.05),
            rgba=(1, 1, 1, 1),
        )
        W, H = 64, 48
        camera, _ = _top_camera(spec, W, H, 50.0)
        model = spec.compile()
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        with _renderer(model, camera, layers=True, floor_z=0.0) as renderer:
            color, depth = renderer.render_layers(data)["c"]
        self.assertEqual((color.shape, color.dtype), ((H, W, 4), np.uint16))
        alpha = color[..., 3] / 65535
        # The box's edge is at u = 31.5; Blender's pixel filter softens a pixel
        # either side of it.
        box, floor = np.s_[:, :31], np.s_[:, 33:]
        self.assertTrue((alpha[box] == 1).all())
        # Along the camera axis: the box top is 0.4 m away in the corner too,
        # where the ray to it is 0.51 m long.
        np.testing.assert_allclose(depth[box], 0.4, atol=1e-3)
        np.testing.assert_allclose(depth[floor], 0.5, atol=1e-3)
        # The floor only shows the box's shadow, darkest against the box.
        self.assertLess(alpha[floor].max(), 1)
        self.assertGreater(alpha[:, 33:36].mean(), alpha[:, -4:].mean() + 0.05)


@need_bundle
class BlenderSceneTest(unittest.TestCase):
    """A task scene's skins and field decal reach Blender."""

    def test_clean_up_spill_has_its_towel_and_spill(self):
        import warnings

        from raiden_sim.render.blender import BlenderRenderer
        from raiden_sim.taskspec import load_task
        from raiden_sim.world.core import build_task_world

        python = _python()
        task = load_task("clean_up_spill")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            world = build_task_world(task, bundle(), camera_size=(160, 90))
        model = world.model
        data = mujoco.MjData(model)
        data.qpos[:] = world.home_qpos
        mujoco.mj_kinematics(model, data)
        mujoco.mj_flex(model, data)
        mujoco.mj_camlight(model, data)
        with BlenderRenderer(
            model,
            {"scene_camera": world.cameras["scene_camera"]},
            bundle=bundle(),
            robot=task.robot,
            station=task.station,
            left_base_body=world.arms["left"].base_body,
            samples=4,
            python=python,
        ) as renderer:
            names = {entry["name"] for _, entry in renderer.geoms}
            self.assertIn("spill/decal", names)
            self.assertEqual(
                [e["name"] for _, e in renderer.deformables], ["towel/skin"]
            )
            self.assertEqual(renderer.info["deformables"], 1)
            renderer.set_texture(
                "spill", np.full((*renderer.fields["spill"][::-1], 4), 255, np.uint8)
            )
            image = renderer.render(data)["scene_camera"]
        self.assertEqual(image.shape, (90, 160, 3))
        self.assertGreater(image.std(), 10)


if __name__ == "__main__":
    unittest.main()
