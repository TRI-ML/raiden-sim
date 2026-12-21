"""The panel's Serve + record keeps every run (rd serve writes into the folder it is given)."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace


def _argv(data_dir: Path):
    from raiden_sim.live.app import CONTROLLERS, SimStation

    station = object.__new__(SimStation)  # the argv only needs the panel's values
    station.config_dir = Path.home() / ".config" / "raiden" / "sim"
    station.data_dir = data_dir
    station.backend = None
    values = {
        "command": "Serve + record",
        "control": next(iter(CONTROLLERS)),
        "port": 8765,
        "action": "joint",
        "extra": "",
    }
    station._gui = {k: SimpleNamespace(value=v) for k, v in values.items()}
    argv = station._command_argv()
    return Path(argv[argv.index("--record-dir") + 1])


class ServeRecordTest(unittest.TestCase):
    def test_each_run_records_into_a_new_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            self.assertEqual(_argv(data), data / "served" / "0000")
            (data / "served" / "0000").mkdir(parents=True)
            self.assertEqual(_argv(data), data / "served" / "0001")
            (data / "served" / "0002").mkdir()
            self.assertEqual(_argv(data), data / "served" / "0001")


if __name__ == "__main__":
    unittest.main()
