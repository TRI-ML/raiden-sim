"""Physical camera perturbation, calibration and scoped visibility contracts."""

import argparse
from dataclasses import dataclass
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest import mock

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from raiden_sim.policy import _bump_spec, _run
from raiden_sim.policy.camera_noise import apply_ego_bump, sample_ego_bump
from raiden_sim.policy.episode import Episode
from raiden_sim.policy.render import PlainCameras, prepare
from raiden_sim.world.core import CameraSpec, _add_camera


@dataclass
class Scene:
    model: object
    cameras: dict
    arms: dict


def scene():
    spec = mujoco.MjSpec.from_string("""<mujoco><worldbody>
      <body name="left_base" pos="0.2 -0.1 0" euler="0 0 25"/>
      <geom name="floor" type="plane" size="2 2 .01" rgba=".2 .3 .4 1"/>
      <geom name="object" type="box" size=".09 .05 .06" pos=".05 0 .06" rgba="1 .1 .1 1"/>
      <geom name="station/bracket" type="box" size=".01 .01 .01" pos="0 0 1.02"/>
    </worldbody></mujoco>""")
    K = np.array([[60.0, 0, 31.5], [0, 60.0, 23.5], [0, 0, 1.0]])
    cameras = {}
    for name, x in (("ego_camera", 0), ("left_wrist_camera", 0.3)):
        pose = np.eye(4)
        pose[:3, :3] = np.diag([1.0, -1.0, -1.0])
        pose[:3, 3] = [x, 0, 1]
        _add_camera(spec.worldbody, name, pose, K, 64, 48)
        cameras[name] = CameraSpec(name, "scene", None, pose, K, 64, 48, ())
    model = spec.compile()
    return Scene(
        model, cameras, {"left": SimpleNamespace(base_body=model.body("left_base").id)}
    )


class PerturbationTest(unittest.TestCase):
    def test_physical_pose_changes_but_reported_calibration_and_physics_do_not(self):
        world = scene()
        model = world.model
        original = world.cameras["ego_camera"].parent_from_camera.copy()
        physics = {
            n: getattr(model, n).copy()
            for n in (
                "geom_pos",
                "geom_quat",
                "geom_contype",
                "geom_conaffinity",
                "geom_group",
                "geom_rgba",
            )
        }
        wrist = model.cam_pos[model.camera("left_wrist_camera").id].copy()
        world, receipt = apply_ego_bump(
            world, "HangMugs", 4, "200,7.5", distribution="fixed-radius"
        )
        nominal = np.array(receipt["nominal_left_from_camera"])
        rendered = np.array(receipt["rendered_left_from_camera"])
        _, translation, axis, angle = sample_ego_bump(
            "HangMugs", 4, 200, 7.5, "fixed-radius"
        )
        np.testing.assert_allclose(
            rendered[:3, 3] - nominal[:3, 3], translation, atol=1e-14
        )
        np.testing.assert_allclose(
            rendered[:3, :3],
            nominal[:3, :3]
            @ Rotation.from_rotvec(axis * np.deg2rad(angle)).as_matrix(),
        )
        np.testing.assert_array_equal(nominal, receipt["reported_left_from_camera"])
        np.testing.assert_array_equal(
            world.cameras["ego_camera"].parent_from_camera, original
        )
        for name, value in physics.items():
            np.testing.assert_array_equal(getattr(model, name), value)
        np.testing.assert_array_equal(
            model.cam_pos[model.camera("left_wrist_camera").id], wrist
        )
        self.assertIn("station/bracket", world.cameras["ego_camera"].hide_geoms)
        self.assertEqual(world.cameras["left_wrist_camera"].hide_geoms, ())
        data = mujoco.MjData(model)
        prepare(model, data)
        ego = model.camera("ego_camera").id
        base = model.body("left_base").id
        left_from_world = data.xmat[base].reshape(3, 3).T
        np.testing.assert_allclose(
            left_from_world @ (data.cam_xpos[ego] - data.xpos[base]), rendered[:3, 3]
        )
        np.testing.assert_allclose(
            left_from_world
            @ data.cam_xmat[ego].reshape(3, 3)
            @ np.diag([1.0, -1.0, -1.0]),
            rendered[:3, :3],
            atol=1e-14,
        )

    def test_reusing_an_episode_does_not_accumulate_noise_or_mount_exclusions(self):
        def episode():
            ep = Episode.__new__(Episode)
            ep.world = scene()
            ep.station_task = "HangMugs"
            ep.ego_bump = (300, 7.5)
            ep.ego_bump_distribution = "fixed-radius"
            ep._ego_bump_hidden = ()
            return ep

        reused, fresh = episode(), episode()
        reused.perturb_camera(1)
        receipt = reused.perturb_camera(4)
        expected = fresh.perturb_camera(4)
        self.assertEqual(receipt, expected)
        np.testing.assert_array_equal(
            reused.world.model.cam_pos, fresh.world.model.cam_pos
        )
        self.assertEqual(
            reused.world.cameras["ego_camera"].hide_geoms,
            fresh.world.cameras["ego_camera"].hide_geoms,
        )

    def test_rendered_ego_changes_but_wrist_frame_does_not(self):
        # Filament tears down the process-global EGL display in another test.
        # Keep this early OpenGL render independent of renderer test ordering.
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "unittest",
                "tests.test_camera_perturbation.PerturbationTest._check_rendered_frames",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def _check_rendered_frames(self):
        world = scene()
        names = list(world.cameras)
        before = PlainCameras(world, names, "mujoco")
        self.addCleanup(before.close)
        original = before.render(mujoco.MjData(world.model))
        world, _ = apply_ego_bump(
            world, "HangMugs", 4, "200,7.5", distribution="fixed-radius"
        )
        after = PlainCameras(world, names, "mujoco")
        self.addCleanup(after.close)
        data = mujoco.MjData(world.model)
        moved = after.render(data)
        self.assertFalse(np.array_equal(original["ego_camera"], moved["ego_camera"]))
        np.testing.assert_array_equal(
            original["left_wrist_camera"], moved["left_wrist_camera"]
        )
        saved = world.model.cam_pos.copy()
        after.right_eyes(data, {"ego_camera": 0.1199})
        np.testing.assert_array_equal(world.model.cam_pos, saved)

    def test_renderer_rebuilds_when_mount_visibility_changes(self):
        ep = Episode.__new__(Episode)
        ep.world, ep.names = scene(), ["ego_camera"]
        ep.renderer, ep.ego_bump = "mujoco", (200, 7.5)
        ep.cameras = mock.Mock(key=("old",))
        old = ep.cameras
        with mock.patch("raiden_sim.policy.render.PlainCameras") as renderer:
            ep._renderer("unused")
            old.close.assert_called_once()
            renderer.assert_called_once()
            ep._renderer("unused")
            renderer.assert_called_once()

    def test_invalid_cli_values_and_live_station_are_rejected(self):
        self.assertEqual(_bump_spec("100,7.5"), (100, 7.5))
        for text in ("-1,7.5", "nan,0", "1,inf", "100", "1,2,3"):
            with self.assertRaises(argparse.ArgumentTypeError):
                _bump_spec(text)
        with self.assertRaisesRegex(SystemExit, "requires --task"):
            _run(SimpleNamespace(task=None, ego_bump=(100, 7.5)))


if __name__ == "__main__":
    unittest.main()
