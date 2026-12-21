"""A Flex-pi server that wants depth: TRI Stereo's runtime and weights are checked up front."""

import sys
import threading
import types
import unittest
from unittest import mock

META = {
    "action_dim": 32,
    "state_dim": 32,
    "action_horizon": 32,
    "per_cam_hw": {
        "cam_high": [256, 320],
        "cam_left_wrist": [224, 224],
        "cam_right_wrist": [224, 224],
    },
}


class FlexPiDepthCheckTest(unittest.TestCase):
    def _client(self, depth: bool):
        from websockets.sync.server import serve

        from raiden_sim.policy.clients import FlexPi, packb

        def handler(conn):
            conn.send(packb({**META, "depth_required": depth}))
            for _ in conn:
                pass

        server = serve(handler, "127.0.0.1", 0)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        client = FlexPi(f"127.0.0.1:{server.socket.getsockname()[1]}")
        self.addCleanup(client.close)
        return client

    def test_missing_runtime_and_weights_are_named(self):
        client = self._client(depth=True)
        predictor = (
            "raiden.depth.tri_stereo.TRIStereoOnnxDepthPredictor.model_available"
        )
        with (
            mock.patch.dict(sys.modules, {"onnxruntime": None}),
            mock.patch(predictor, return_value=False),
        ):
            with self.assertRaises(RuntimeError) as caught:
                client.check_depth()
        text = str(caught.exception)
        self.assertIn("onnxruntime-gpu", text)
        self.assertIn("stereo_c64.onnx", text)
        self.assertIn("weights/tri_stereo", text)

    def test_nothing_to_check_without_depth_or_with_both_present(self):
        self._client(depth=False).check_depth()
        client = self._client(depth=True)
        predictor = (
            "raiden.depth.tri_stereo.TRIStereoOnnxDepthPredictor.model_available"
        )
        with (
            mock.patch.dict(
                sys.modules, {"onnxruntime": types.ModuleType("onnxruntime")}
            ),
            mock.patch(predictor, return_value=True),
        ):
            client.check_depth()


if __name__ == "__main__":
    unittest.main()
