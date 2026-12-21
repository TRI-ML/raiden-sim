"""Raiden's own controller, recorder and converter, end to end on the sim."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from ._common import need_bundle


@need_bundle
class StationEpisodeTest(unittest.TestCase):
    def test_record_and_convert_an_episode_with_unchanged_station_code(self):
        script = Path(__file__).with_name("station_episode.py")
        with tempfile.TemporaryDirectory() as directory:
            args = [sys.executable, str(script), directory]
            if os.environ.get("RAIDEN_SIM_ASSETS"):
                args.append(os.environ["RAIDEN_SIM_ASSETS"])
            result = subprocess.run(args, capture_output=True, text=True, timeout=600)
            self.assertEqual(result.returncode, 0, result.stderr[-3000:])
            summary = json.loads(result.stdout.strip().splitlines()[-1])
        self.assertTrue(summary["station"].startswith("sim-"))
        self.assertEqual(summary["s3_raw_stage"], "sim/raw")
        self.assertLess(summary["tracking_error_rad"], 0.01)
        self.assertLess(summary["home_error_rad"], 0.02)
        self.assertEqual(summary["metadata"]["status"], "success")
        self.assertEqual(summary["hardware"]["backend"], "sim")
        counts = set(summary["rgb_frames"].values())
        self.assertEqual(len(counts), 1)  # every camera converted to the same length
        self.assertGreater(counts.pop(), 20)
        # Converted wrist-camera poses vs the sim's true cameras: the YAM-Pro
        # tracks Raiden's kinematics to a few millimetres (see test_world).
        self.assertLess(summary["wrist_extrinsics_error_mm"]["max"], 6.0)


if __name__ == "__main__":
    unittest.main()
