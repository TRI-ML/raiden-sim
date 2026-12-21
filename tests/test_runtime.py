"""Simulated arms and cameras behave like the station's hardware."""

import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from ._common import bundle, need_bundle


@need_bundle
class RuntimeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from raiden_sim.backend import SimBackend

        cls.directory = tempfile.TemporaryDirectory()
        cls.backend = SimBackend(
            {
                "task": "pick_cube",
                "viewer": "false",
                "config_dir": cls.directory.name,
                "camera_size": "320x180",
                "fps": "15",
                "shadows": "false",
                "assets": str(bundle().root),
            }
        )

    @classmethod
    def tearDownClass(cls):
        cls.backend.close()
        cls.directory.cleanup()

    def arm(self, side="left"):
        from i2rt.robots.utils import GripperType

        return self.backend.make_arm(
            role="follower",
            side=side,
            channel=f"can_follower_{side[0]}",
            gripper_type=GripperType.LINEAR_4310,
        )

    def test_follower_tracks_position_targets_with_station_gains(self):
        from raiden.robot.controller import FOLLOWER_KD, FOLLOWER_KP

        arm = self.arm()
        arm.update_kp_kd(FOLLOWER_KP, FOLLOWER_KD)
        target = np.array([0.4, 0.9, 0.8, -0.3, 0.2, 0.1, 0.3])
        arm.command_joint_pos(target)
        time.sleep(1.5)
        self.assertLess(np.abs(arm.get_joint_pos()[:6] - target[:6]).max(), 0.01)
        info = arm.get_robot_info()
        np.testing.assert_array_equal(info["kp"], FOLLOWER_KP[:6])
        obs = arm.get_observations()
        self.assertEqual(
            set(obs),
            {
                "joint_pos",
                "joint_vel",
                "joint_eff",
                "gripper_pos",
                "gripper_vel",
                "gripper_eff",
            },
        )
        self.assertEqual(obs["joint_pos"].shape, (6,))
        arm.close()

    def test_zero_gains_make_the_arm_compliant_and_restoring_them_holds(self):
        from raiden.robot.controller import FOLLOWER_KD, FOLLOWER_KP

        arm = self.arm("right")
        arm.update_kp_kd(np.zeros(7), np.zeros(7))
        time.sleep(0.2)
        port = self.backend.physics.ports["right"]
        self.assertFalse(port.gripper_enabled)
        np.testing.assert_array_equal(port.kp, np.zeros(6))
        arm.update_kp_kd(FOLLOWER_KP, FOLLOWER_KD)
        time.sleep(0.2)
        self.assertTrue(port.gripper_enabled)
        arm.close()

    def test_camera_recording_round_trips_through_the_converter_format(self):
        from raiden_sim.camera import open_recording

        camera = self.backend.make_camera(
            name="scene_camera", camera_type="sim", serial="sim:scene_camera", fps=15
        )
        camera.open()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scene_camera.simcam"
            camera.start_recording(path)
            stamps = []
            for _ in range(10):
                self.assertTrue(camera.grab())
                stamps.append(camera.get_frame().timestamp_ns)
            camera.stop_recording()
            self.assertEqual(stamps, sorted(stamps))
            playback = open_recording("scene_camera", path)
            frames = 0
            while playback.grab():
                frame = playback.get_frame()
                self.assertEqual(frame.color.shape, (180, 320, 3))
                frames += 1
            self.assertEqual(frames, 10)
            np.testing.assert_array_equal(np.load(path / "timestamps.npy"), stamps)
            info = playback.get_camera_info()
            self.assertEqual((info["width"], info["height"]), (320, 180))
            playback.close()
        camera.close()

    def test_provenance_names_every_versioned_input(self):
        provenance = self.backend.provenance()
        for key in (
            "raiden_sim",
            "mujoco",
            "assets",
            "task",
            "station",
            "robot",
            "physics",
            "layout_seed",
        ):
            self.assertIn(key, provenance)
        self.assertEqual(provenance["mujoco"], "4.0.0")
        self.assertEqual(len(provenance["model_sha256"]), 64)
        self.assertIn("raiden_sim_git", provenance)
        self.assertEqual(self.backend.station_name().split("-")[0], "sim")


if __name__ == "__main__":
    unittest.main()
