"""A running sim station and the ``rd --sim`` commands that attach to it."""

import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

import numpy as np

from tests._common import need_bundle


class FrameSlotsTest(unittest.TestCase):
    def test_newest_frame_round_trip(self):
        from raiden_sim.live import wire
        from raiden_sim.render.core import Frame

        size = wire.FrameSlots.size(width=8, height=4, depth=True, nq=5)
        buf = bytearray(size)
        writer = wire.FrameSlots(buf, width=8, height=4, depth=True, nq=5)
        reader = wire.FrameSlots(buf, width=8, height=4, depth=True, nq=5)
        self.assertIsNone(reader.read(0))
        for seq in (1, 2, 3):
            writer.write(
                Frame(
                    seq=seq,
                    color_bgr=np.full((4, 8, 3), seq, np.uint8),
                    depth=np.full((4, 8), 0.5 * seq, np.float32),
                    timestamp_ns=1000 + seq,
                    qpos=np.arange(5.0) + seq,
                    state_seq=10 + seq,
                )
            )
        frame = reader.read(0)
        self.assertEqual(
            (frame.seq, frame.timestamp_ns, frame.state_seq), (3, 1003, 13)
        )
        self.assertEqual(int(frame.color_bgr.max()), 3)
        np.testing.assert_allclose(frame.depth, 1.5)
        np.testing.assert_allclose(frame.qpos, np.arange(5.0) + 3)
        self.assertIsNone(reader.read(3))  # nothing newer

    def test_attach_refuses_station_options(self):
        from raiden_sim.live.remote import AttachedSimBackend

        with self.assertRaises(ValueError) as caught:
            AttachedSimBackend({"camera_size": "64x64"}, Path("/nonexistent.sock"))
        self.assertIn("--sim-camera_size", str(caught.exception))

    def test_blocks_opened_from_many_threads_outlive_the_command(self):
        """Each camera opens its block in its own thread (``raiden-sim policy``);
        none may be left tracked, or the command's exit unlinks the station's block."""
        import uuid
        from multiprocessing import shared_memory

        names = [f"rs{uuid.uuid4().hex[:8]}c{i}" for i in range(16)]
        owned = [
            shared_memory.SharedMemory(name=n, create=True, size=4096) for n in names
        ]
        child = textwrap.dedent(
            f"""
            import threading
            from raiden_sim.live.remote import _attach
            names = {names!r}
            barrier = threading.Barrier(len(names))
            held = []
            def open_block(name):
                barrier.wait()
                held.append(_attach(name))
            threads = [threading.Thread(target=open_block, args=(n,)) for n in names]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            for block in held:
                block.close()
            """
        )
        try:
            for _ in range(3):
                out = subprocess.run(
                    [sys.executable, "-c", child],
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
                self.assertEqual(out.returncode, 0, out.stderr[-2000:])
                gone = []
                for name in names:
                    try:
                        shared_memory.SharedMemory(name=name).close()
                    except FileNotFoundError:
                        gone.append(name)
                self.assertEqual(gone, [], out.stderr[-500:])
        finally:
            for block in owned:
                block.close()
                try:
                    block.unlink()
                except FileNotFoundError:
                    pass


_CLIENT = textwrap.dedent(
    """
    import json, sys, time
    import numpy as np
    from raiden.hardware import activate
    from raiden_sim.backend import create_backend

    b = activate(create_backend({"config_dir": sys.argv[1]}))
    arm = b.make_arm(role="follower", side="left", channel="can_follower_l", gripper_type=None)
    q0 = arm.get_joint_pos()
    target = q0.copy(); target[0] += 0.2
    for _ in range(150):
        arm.command_joint_pos(target); time.sleep(0.01)
    moved = float(arm.get_joint_pos()[0] - q0[0])
    cam = b.make_camera(name="ego_camera", camera_type="sim", serial="sim:ego_camera", fps=10)
    cam.open()
    grabbed = sum(cam.grab() for _ in range(5))
    shape = list(cam.get_frame().color.shape)
    print(json.dumps({"backend": type(b).__name__, "moved": moved, "grabbed": grabbed, "shape": shape}))
    """
)


@need_bundle
class AttachTest(unittest.TestCase):
    def test_a_command_attaches_and_its_arms_are_released(self):
        from raiden_sim.live import wire
        from raiden_sim.backend import SimBackend
        from raiden_sim.live.host import StationHost, live_station

        with tempfile.TemporaryDirectory() as tmp:
            backend = SimBackend(
                {
                    "task": "pick_cube",
                    "viewer": "false",
                    "config_dir": tmp,
                    "camera_size": "160x90",
                    "fps": "10",
                    "shadows": "false",
                }
            )
            host = StationHost(backend, wire.socket_path(tmp))
            try:
                self.assertTrue(live_station(wire.socket_path(tmp)))
                out = subprocess.run(
                    [sys.executable, "-c", _CLIENT, tmp],
                    capture_output=True,
                    text=True,
                    timeout=300,
                    env={**os.environ, "RAIDEN_CONFIG_DIR": tmp},
                )
                self.assertEqual(out.returncode, 0, out.stderr[-2000:])
                result = json.loads(out.stdout.strip().splitlines()[-1])
                self.assertEqual(result["backend"], "AttachedSimBackend")
                self.assertAlmostEqual(result["moved"], 0.2, delta=0.02)
                self.assertEqual(result["grabbed"], 5)
                self.assertEqual(result["shape"], [90, 160, 3])
                self.assertEqual(host.clients(), [])  # the exited command let go
            finally:
                host.close()
                backend.close()
            self.assertFalse(live_station(wire.socket_path(tmp)))


@need_bundle
class HealTest(unittest.TestCase):
    def test_a_removed_frame_block_is_recreated_for_the_next_command(self):
        from multiprocessing import shared_memory

        from raiden_sim.live import wire
        from raiden_sim.backend import SimBackend
        from raiden_sim.live.host import StationHost
        from raiden_sim.live.remote import _attach

        with tempfile.TemporaryDirectory() as tmp:
            backend = SimBackend(
                {
                    "task": "pick_cube",
                    "viewer": "false",
                    "config_dir": tmp,
                    "camera_size": "160x90",
                    "fps": "10",
                    "shadows": "false",
                }
            )
            host = StationHost(backend, wire.socket_path(tmp))
            try:
                gone = host.describe()["cameras"]["ego_camera"]["shm"]
                shared_memory.SharedMemory(
                    name=gone
                ).unlink()  # someone else removes it
                fresh = host.describe()["cameras"]["ego_camera"]["shm"]
                self.assertNotEqual(fresh, gone)
                block = _attach(fresh)
                block.close()
            finally:
                host.close()
                backend.close()


if __name__ == "__main__":
    unittest.main()
