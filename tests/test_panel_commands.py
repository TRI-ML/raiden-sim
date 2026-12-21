"""The station panel's command lines reach the station they were run from."""

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock


def _station(config_dir: Path, command: str):
    from raiden_sim.live.app import CONTROLLERS, SimStation

    station = object.__new__(SimStation)  # the argv only needs the panel's values
    station.config_dir = Path(config_dir)
    station.data_dir = Path("/tmp/data")
    station.backend = SimpleNamespace(
        task=SimpleNamespace(name="toast_bread", station_tasks=("ToastBread",))
    )
    values = {
        "command": command,
        "control": next(iter(CONTROLLERS)),
        "teacher": "me",
        "port": 8765,
        "action": "joint",
        "model": "pi05",
        "server": "gpu:8000",
        "wrists": False,
        "extra": "",
    }
    station._gui = {k: SimpleNamespace(value=v) for k, v in values.items()}
    return station


class PanelArgvTest(unittest.TestCase):
    def test_every_command_names_a_station_on_another_config_dir(self):
        other = Path("/tmp/other-sim-config")
        for command in ("Teleop", "Record", "Serve", "Serve + record", "Calibrate"):
            argv = _station(other, command)._command_argv()
            self.assertIn("--sim-config-dir", argv, command)
            self.assertEqual(argv[argv.index("--sim-config-dir") + 1], str(other))
        argv = _station(other, "Policy")._command_argv()
        self.assertEqual(Path(argv[0]).name, "raiden-sim")
        self.assertEqual(argv[argv.index("--config-dir") + 1], str(other))

    def test_the_default_config_dir_stays_off_the_line(self):
        default = Path.home() / ".config" / "raiden" / "sim"
        argv = _station(default, "Policy")._command_argv()
        self.assertNotIn("--config-dir", argv)

    def test_policy_attaches_to_the_given_station(self):
        from raiden_sim import cli
        from raiden_sim.policy import station

        seen = {}

        def fake_backend(options):
            seen.update(options)
            return SimpleNamespace(close=lambda: None)  # not attached: run() exits

        with mock.patch("raiden_sim.backend.create_backend", fake_backend):
            with self.assertRaises(SystemExit) as caught:
                cli.main(
                    [
                        "policy",
                        "--model",
                        "pi05",
                        "--server",
                        "x:1",
                        "--config-dir",
                        "/tmp/s2",
                    ]
                )
        self.assertIn("No station is running", str(caught.exception))
        self.assertEqual(seen, {"config_dir": "/tmp/s2"})
        self.assertTrue(callable(station.run))


if __name__ == "__main__":
    unittest.main()
