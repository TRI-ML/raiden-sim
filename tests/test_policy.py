"""The policy executor, the model clients and the camera look, without a GPU or a model server."""

import threading
import unittest

import numpy as np

from raiden_sim.policy.executor import (
    ARM,
    EStop,
    Executor,
    Planner,
    Settings,
    arm_commands,
)


def _plan(rows, value):
    return np.full((rows, 14), float(value))


class PlannerTest(unittest.TestCase):
    def test_nothing_before_the_first_plan_arrives(self):
        p = Planner(ramp_ticks=1)
        p.add(0, 3, _plan(32, 1.0))
        self.assertIsNone(p.target(2, np.zeros(14), None))
        np.testing.assert_allclose(p.target(3, np.zeros(14), None), 1.0)

    def test_ensemble_weights_the_newest_plans_most(self):
        p = Planner(ensemble_max=6, tau=0.1, ramp_ticks=1)
        p.add(0, 0, _plan(32, 0.0))
        p.add(3, 3, _plan(32, 1.0))
        p.target(3, np.zeros(14), None)  # the ramp starts here
        w = np.exp(0.1 * np.arange(2))
        expected = (w[0] * 0.0 + w[1] * 1.0) / w.sum()
        np.testing.assert_allclose(p.target(4, np.zeros(14), None), expected)

    def test_ensemble_keeps_the_newest_six_covering_plans(self):
        p = Planner(ensemble_max=6, tau=0.1, ramp_ticks=1)
        for i in range(8):
            p.add(i, i, _plan(32, i))
        w = np.exp(0.1 * np.arange(6))
        expected = (w * np.arange(2, 8)).sum() / w.sum()
        np.testing.assert_allclose(p.target(8, np.zeros(14), None), expected)

    def test_plan_rows_count_from_the_capture_tick(self):
        p = Planner(ensemble_max=1, ramp_ticks=1)
        rows = np.repeat(np.arange(32.0)[:, None], 14, axis=1)
        p.add(10, 12, rows)
        np.testing.assert_allclose(p.target(12, np.zeros(14), None), 2.0)
        np.testing.assert_allclose(p.target(20, np.zeros(14), None), 10.0)

    def test_starved_tick_eases_halfway_to_the_last_row(self):
        p = Planner(ensemble_max=1, ramp_ticks=1)
        p.add(0, 0, _plan(4, 2.0))
        p.target(0, np.zeros(14), None)
        np.testing.assert_allclose(p.target(4, np.zeros(14), np.zeros(14)), 1.0)

    def test_ramp_blends_from_the_measured_pose(self):
        p = Planner(ramp_ticks=15)
        p.add(0, 0, _plan(32, 1.5))
        start = np.full(14, 0.5)
        first = p.target(0, start, None)
        np.testing.assert_allclose(first, 0.5 + 1.0 / 15)
        later = [p.target(t, np.zeros(14), None) for t in range(1, 16)]
        np.testing.assert_allclose(later[13], 1.5)  # tick 14: the ramp is done
        np.testing.assert_allclose(later[-1], 1.5)


class ExecutorTest(unittest.TestCase):
    def test_dense_queries_and_latency(self):
        ex = Executor(Settings(query_every=3, latency=3, ramp_ticks=1))
        self.assertEqual([t for t in range(10) if ex.query_due(t)], [0, 3, 6, 9])
        ex.add(0, _plan(32, 0.1))
        self.assertIsNone(ex.step(2, lambda: np.zeros(14)))
        np.testing.assert_allclose(ex.step(3, lambda: np.zeros(14)), 0.1)

    def test_chunk_mode_plays_the_newest_plan_at_once(self):
        ex = Executor(Settings(plan_mode="chunk", exec_rows=32, ramp_ticks=1))
        self.assertEqual([t for t in range(70) if ex.query_due(t)], [0, 32, 64])
        ex.add(0, _plan(32, 0.1))
        np.testing.assert_allclose(ex.step(0, lambda: np.zeros(14)), 0.1)
        ex.add(32, _plan(32, 0.15))
        np.testing.assert_allclose(ex.step(32, lambda: np.zeros(14)), 0.15)

    def test_estop_on_a_target_jump(self):
        ex = Executor(Settings(plan_mode="chunk", ramp_ticks=1, max_joint_delta=0.2))
        rows = np.zeros((32, 14))
        rows[1:, 0] = 0.25
        ex.add(0, rows)
        ex.step(0, lambda: np.zeros(14))
        with self.assertRaises(EStop) as stop:
            ex.step(1, lambda: np.zeros(14))
        self.assertAlmostEqual(stop.exception.jump, 0.25)

    def test_gripper_jumps_are_not_guarded(self):
        ex = Executor(Settings(plan_mode="chunk", ramp_ticks=1, max_joint_delta=0.2))
        rows = np.zeros((32, 14))
        rows[1:, 6] = 1.0
        ex.add(0, rows)
        ex.step(0, lambda: np.zeros(14))
        self.assertEqual(ex.step(1, lambda: np.zeros(14))[6], 1.0)

    def test_leash_lowpass_then_slew_cap_on_the_arms_only(self):
        s = Settings(
            plan_mode="chunk", ramp_ticks=1, leash=0.2, lowpass=0.5, slew_cap=0.05
        )
        ex = Executor(s)
        ex.add(0, _plan(32, 0.0))
        ex.step(0, lambda: np.zeros(14))
        ex.add(1, _plan(32, 1.0), arrival=1)
        reads = []

        def measured():
            reads.append(1)
            return np.zeros(14)

        cmd = ex.step(1, measured)
        self.assertEqual(len(reads), 2)  # the tick's reading and the leash's
        # leash to 0.2, low-pass halfway (0.1), slew cap 0.05
        np.testing.assert_allclose(cmd[ARM], 0.05)
        self.assertEqual(cmd[6], 1.0)
        self.assertEqual(cmd[13], 1.0)

    def test_guard_compares_targets_before_the_slew_cap(self):
        ex = Executor(Settings(plan_mode="chunk", ramp_ticks=1, slew_cap=0.01))
        rows = np.zeros((32, 14))
        rows[1:, 0] = 0.15
        ex.add(0, rows)
        ex.step(0, lambda: np.zeros(14))
        self.assertAlmostEqual(ex.step(1, lambda: np.zeros(14))[0], 0.01)
        # the next target equals the last uncapped one: no jump, though the arm lags
        self.assertAlmostEqual(ex.step(2, lambda: np.zeros(14))[0], 0.02)

    def test_arm_commands_clip_the_grippers(self):
        command = np.zeros(14)
        command[6], command[13] = 1.2, -0.1
        left, right = arm_commands(command)
        self.assertEqual((left[6], right[6]), (1.0, 0.0))


def _upright_images(h=720, w=1280):
    rng = np.random.default_rng(0)
    names = ("ego_camera", "left_wrist_camera", "right_wrist_camera")
    return {n: rng.integers(0, 255, (h, w, 3), dtype=np.uint8) for n in names}


class ClientMessageTest(unittest.TestCase):
    def test_msgpack_numpy_round_trip(self):
        from raiden_sim.policy.clients import packb, unpackb

        msg = {
            "a": np.arange(6, dtype=np.float32).reshape(2, 3),
            "s": "x",
            "g": np.int64(3),
        }
        out = unpackb(packb(msg))
        np.testing.assert_array_equal(out["a"], msg["a"])
        self.assertEqual(out["s"], "x")
        self.assertEqual(out["g"], 3)

    def test_pi05_sends_frames_squeezed_to_448_by_256(self):
        from raiden_sim.policy.clients import Observation, Pi05

        obs = Observation(_upright_images(), np.zeros(14), "Do it")
        msg = Pi05.message(Pi05.__new__(Pi05), obs)
        self.assertEqual(msg["method"], "infer")
        for key in (
            "observation/image_head",
            "observation/image_left_wrist",
            "observation/image_right_wrist",
        ):
            self.assertEqual(msg["obs"][key].shape, (256, 448, 3))
        self.assertEqual(msg["obs"]["observation/state"].dtype, np.float32)
        self.assertEqual(msg["obs"]["prompt"], "Do it")

    def test_cosmos3_sends_the_right_wrist_raw_inside_180_by_320(self):
        from raiden_sim.policy.clients import Cosmos3, Observation

        images = _upright_images()
        client = Cosmos3.__new__(Cosmos3)
        client.tick = 0
        msg = Cosmos3.message(client, Observation(images, np.zeros(14), "p"))
        self.assertEqual(msg["ego_camera"].shape, (180, 320, 3))
        raw = images["right_wrist_camera"][::-1, ::-1]
        import cv2

        expected = cv2.resize(raw, (320, 180), interpolation=cv2.INTER_AREA)
        np.testing.assert_array_equal(msg["right_wrist_camera"], expected)

    def test_foundry_shrinks_to_the_server_geometry(self):
        from raiden_sim.policy.clients import _geometry, _shrink

        geometry = _geometry("384x384_RESIZE_NO_CROP")
        self.assertEqual(geometry, (384, 384, "RESIZE_NO_CROP"))
        image = np.zeros((720, 1280, 3), np.uint8)
        self.assertEqual(_shrink(image, geometry).shape, (384, 384, 3))
        small = np.zeros((100, 100, 3), np.uint8)
        self.assertIs(_shrink(small, geometry), small)  # never enlarged

    def test_flexpi_state_is_the_grasp_site_and_joints(self):
        from raiden_sim.policy.clients import FlexPi
        from raiden_sim.world.station import raiden_grasp_fk

        client = _flexpi()
        q = np.array(
            [0.1, 0.5, 0.6, -0.2, 0.1, 0.3, 0.8, -0.1, 0.4, 0.5, 0.2, 0.0, -0.3, 0.2]
        )
        s = FlexPi.state32(client, q)
        fk = raiden_grasp_fk()
        T = fk(q[:6])
        np.testing.assert_allclose(s[0:3], T[:3, 3], atol=1e-6)
        np.testing.assert_allclose(s[3:9], T[:2, :3].reshape(-1), atol=1e-6)
        np.testing.assert_allclose(s[[18, 19]], q[[6, 13]], atol=1e-7)
        np.testing.assert_allclose(s[20:26], q[:6], atol=1e-7)
        np.testing.assert_allclose(s[26:32], q[7:13], atol=1e-7)

    def test_websocket_clients_against_a_local_server(self):
        from websockets.sync.server import serve

        from raiden_sim.policy.clients import (
            FlexPi,
            Observation,
            Pi05,
            packb,
            unpackb,
        )

        seen = []

        def handler(conn):
            conn.send(packb(META))
            for msg in conn:
                obs = unpackb(msg)
                seen.append(obs)
                if "method" in obs:  # pi05
                    conn.send(packb({"actions": np.ones((32, 14), np.float32)}))
                else:
                    a = np.zeros((32, 32), np.float32)
                    a[:, 20:26], a[:, 18] = 0.5, 0.25
                    conn.send(packb({"actions": a}))

        with serve(handler, "127.0.0.1", 0) as server:
            port = server.socket.getsockname()[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            obs = Observation(_upright_images(), np.zeros(14), "p")
            pi05 = Pi05(f"127.0.0.1:{port}")
            plan = pi05.infer(obs)
            pi05.close()
            self.assertEqual(plan.shape, (32, 14))
            flexpi = FlexPi(f"127.0.0.1:{port}")
            self.assertFalse(flexpi.needs_depth)
            plan = flexpi.infer(obs)
            np.testing.assert_allclose(plan[:, :6], 0.5)
            np.testing.assert_allclose(plan[:, 6], 0.25)
            np.testing.assert_allclose(plan[:, 7:], 0.0)
            flexpi.close()
            server.shutdown()
        req = seen[-1]
        self.assertEqual(req["observation/image_cam_high"].shape, (256, 320, 3))
        self.assertEqual(req["observation/image_cam_left_wrist"].shape, (224, 224, 3))
        self.assertEqual(req["observation/state"].shape, (32,))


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


def _flexpi():
    """A FlexPi client without a server (its FK only)."""
    from importlib import resources

    import mujoco

    from raiden_sim.policy.clients import FlexPi

    client = FlexPi.__new__(FlexPi)
    xml = resources.files("raiden_sim") / "kinematics" / "raiden_yam_4310_linear.xml"
    client._fk_model = mujoco.MjModel.from_xml_string(xml.read_text())
    client._fk_data = mujoco.MjData(client._fk_model)
    client._site = client._fk_model.site("grasp_site").id
    return client


class LookTest(unittest.TestCase):
    def test_room_mix_matches_linear_light_mixing(self):
        from raiden_sim.policy.look import linear_to_srgb, room_mix, srgb_to_linear

        rng = np.random.default_rng(1)
        station = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
        room = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
        alpha = rng.random((64, 64)).astype(np.float32)
        a = alpha[..., None]
        mixed = srgb_to_linear(station / 255) * a + srgb_to_linear(room / 255) * (1 - a)
        reference = np.rint(linear_to_srgb(mixed) * 255)
        diff = np.abs(room_mix(station, alpha, room).astype(int) - reference)
        self.assertLessEqual(diff.max(), 1)
        self.assertLess((diff > 0).mean(), 1e-3)

    def test_camera_luts_without_a_task_entry_are_the_response(self):
        from raiden_sim.policy.look import camera_luts

        look = {"cameras": {"ego_camera": {"spline": {"x": [0, 1], "y": [0, 1]}}}}
        lut = camera_luts(look, "Unknown")["ego_camera"]
        np.testing.assert_array_equal(lut[0, :, 0], np.arange(256))

    def test_auto_exposure_settles_toward_the_target(self):
        from raiden_sim.policy.look import CameraLook

        look = {
            "cameras": {"ego_camera": {"spline": {"x": [0, 1], "y": [0, 1]}}},
            "auto_exposure": {"targets": {"ego_camera": 110.0}, "tau_s": 0.3},
        }
        cam = CameraLook(look, "Unknown", None)
        dark = np.full((72, 128, 3), 40, np.uint8)
        out = cam.apply({"ego_camera": dark.copy()}, 0.0)["ego_camera"]
        self.assertGreater(out.mean(), 90)
        gain = cam.exposure["ego_camera"][0]
        cam.apply({"ego_camera": dark.copy()}, 1.0 / 30)
        self.assertGreaterEqual(cam.exposure["ego_camera"][0], gain * 0.99)


class EpisodeHelpersTest(unittest.TestCase):
    def test_parse_ics(self):
        from raiden_sim.policy.episode import parse_ics

        self.assertEqual(parse_ics("0-2,7"), [0, 1, 2, 7])

    def test_ood_bank(self):
        import dataclasses

        from raiden_sim.policy.episode import with_bank
        from raiden_sim.taskspec import load_task

        task = load_task("toast_bread")
        self.assertEqual(with_bank(task, True).layout["bank"], "toast_bread_ood")
        self.assertIs(with_bank(task, False), task)
        self.assertTrue(dataclasses.is_dataclass(with_bank(task, True)))

    def test_prompts_and_settings_cover_the_models(self):
        from raiden_sim.policy.clients import MODELS, PROMPTS, SETTINGS
        from raiden_sim.policy.episode import TASKS

        self.assertEqual(set(SETTINGS), set(MODELS))
        self.assertEqual(set(PROMPTS), set(TASKS))
        self.assertEqual(SETTINGS["flexpi"].plan_mode, "chunk")


if __name__ == "__main__":
    unittest.main()
