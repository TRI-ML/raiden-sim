"""Numerical contracts for the camera-radius sweep; no renderer required."""

import unittest

import numpy as np

from raiden_sim.policy.camera_noise import sample_ego_bump


class CameraNoiseTests(unittest.TestCase):
    def test_completed_gaussian_draw_is_preserved(self):
        seed, t, axis, angle = sample_ego_bump("PlaceTeaBagInTeapot", 0, 30, 7.5)
        self.assertEqual(seed, 2831837250)
        # Frozen receipt from the completed experiment, not recomputed RNG values.
        np.testing.assert_allclose(
            t * 1000,
            [-2.0410263086407925, -13.276342855892619, 7.405975239369704],
            atol=1e-12,
        )
        self.assertAlmostEqual(angle, -4.6927678740211345, places=12)

    def test_radius_sweep_retains_rotation_and_direction(self):
        for task in ["PlaceTeaBagInTeapot", "HangMugs", "SortUtensils", "CleanUpSpill"]:
            for ic in range(35):
                seed, t, axis, angle = sample_ego_bump(task, ic, 30, 7.5)
                for radius in [50, 100, 150, 200, 300]:
                    rs, rt, ra, rd = sample_ego_bump(
                        task, ic, radius, 7.5, "fixed-radius"
                    )
                    self.assertEqual((rs, rd), (seed, angle))
                    self.assertAlmostEqual(np.linalg.norm(rt) * 1000, radius, places=10)
                    np.testing.assert_allclose(
                        rt / np.linalg.norm(rt), t / np.linalg.norm(t), atol=1e-14
                    )
                    np.testing.assert_array_equal(ra, axis)

    def test_zero_and_invalid_inputs(self):
        _, t, _, angle = sample_ego_bump("HangMugs", 0, 0, 0, "fixed-radius")
        np.testing.assert_array_equal(t, np.zeros(3))
        self.assertEqual(angle, 0)
        for t, r in [(-1, 1), (1, -1), (np.nan, 0), (0, np.inf)]:
            with self.assertRaises(ValueError):
                sample_ego_bump("HangMugs", 0, t, r)
        with self.assertRaises(ValueError):
            sample_ego_bump("HangMugs", 0, 1, 1, "typo")


if __name__ == "__main__":
    unittest.main()
