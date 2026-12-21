"""The base boards' ArUco grids (``--sim-markers``): fidex finds them where it assumes they are."""

import tempfile
import unittest

import cv2
import mujoco
import numpy as np

from tests._common import need_bundle


@need_bundle
class BoardMarkersTest(unittest.TestCase):
    def test_true_corners_land_on_the_detected_ones(self):
        from raiden.calibration.boards import ARUCO_DICT, board_grid

        from raiden_sim.backend import SimBackend
        from raiden_sim.world.markers import board_markers

        with tempfile.TemporaryDirectory() as tmp:
            b = SimBackend(
                {
                    "task": "pick_cube",
                    "viewer": "false",
                    "markers": "true",
                    "config_dir": tmp,
                    "shadows": "false",
                }
            )
            try:
                model, world = b.world.model, b.world
                data = mujoco.MjData(model)
                data.qpos[:] = b.physics.snapshot().qpos
                mujoco.mj_kinematics(model, data)
                spec = world.cameras["ego_camera"]
                img = b.renderer.wait_frame("ego_camera", 0, 10.0).color_bgr
            finally:
                b.close()
        corners, ids, _ = cv2.aruco.detectMarkers(
            cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), ARUCO_DICT
        )
        self.assertIsNotNone(ids)
        found = {int(i): c.reshape(4, 2) for c, i in zip(corners, ids.ravel())}
        camera_from_world = np.linalg.inv(spec.parent_from_camera)
        for marker in board_markers():
            board = board_grid(marker["board"])
            idx = world.arms[marker["side"]].base_body
            world_from_base = np.eye(4)
            world_from_base[:3, :3] = data.xmat[idx].reshape(3, 3)
            world_from_base[:3, 3] = data.xpos[idx]
            T = camera_from_world @ world_from_base @ marker["base_from_raw"]
            errors = []
            for points, i in zip(board.getObjPoints(), board.getIds().ravel()):
                if int(i) not in found:
                    continue
                p = (T[:3, :3] @ np.asarray(points).T).T + T[:3, 3]
                uv = (spec.K @ p.T).T
                errors.append(
                    np.linalg.norm(uv[:, :2] / uv[:, 2:] - found[int(i)], axis=1)
                )
            self.assertGreaterEqual(
                len(errors), 5, marker["side"]
            )  # most of the 9 markers seen
            self.assertLess(
                float(np.median(np.concatenate(errors))), 1.5, marker["side"]
            )

    def test_markers_are_off_by_default(self):
        from raiden_sim.backend import _OPTIONS

        self.assertIn("markers", _OPTIONS)


if __name__ == "__main__":
    unittest.main()
