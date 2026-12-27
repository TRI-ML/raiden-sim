"""The exported experiment has complete pairs and partitions without duplicates."""

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from experiments.camera_perturbation.run import execute, jobs, verify


class ExperimentTest(unittest.TestCase):
    def test_launcher_requires_a_valid_result_and_preserves_previous_outputs(self):
        # A tiny subprocess stands in for a policy run; exercise process/output
        # handling without depending on a model server or GPU inference.
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(
                output=Path(directory), timeout=10, provenance={"runtime": "test"}
            )
            job = dict(
                method="pi05", task="HangMugs", seed=2, condition="iid", radius_mm=200
            )

            def valid_command(job, args, output):
                code = (
                    "from pathlib import Path; "
                    f"Path({str(output / 'HangMugs_id_02.json')!r}).write_text("
                    '\'{"seed": 2, "error": null}\')'
                )
                return [sys.executable, "-c", code]

            with mock.patch(
                "experiments.camera_perturbation.run.command", valid_command
            ):
                outcome = execute(job, args)
                self.assertEqual(outcome["status"], "complete")
                receipt = json.loads(
                    (Path(outcome["output"]) / "launch.json").read_text()
                )
                self.assertEqual(receipt["provenance"], args.provenance)
                with self.assertRaises(FileExistsError):
                    execute(job, args)
                # An exit code of zero alone cannot stand in for the noise receipt.
                outcome = execute({**job, "condition": "ood_camera"}, args)
                self.assertEqual(outcome["status"], "error")

    def test_frozen_cohort_and_noise(self):
        self.assertEqual(
            verify(),
            dict(
                episodes=1960,
                cells=56,
                n_per_cell=35,
                n_per_policy_per_arm=140,
                camera_assignments=171,
            ),
        )

    def test_shards_cover_the_same_paired_cohort(self):
        all_jobs = jobs("cosmos3")
        self.assertEqual(len(all_jobs), 280)
        shards = [all_jobs[i::7] for i in range(7)]
        keys = [
            (j["task"], j["condition"], j["seed"]) for shard in shards for j in shard
        ]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertEqual(
            set(keys), {(j["task"], j["condition"], j["seed"]) for j in all_jobs}
        )
        for task in {j["task"] for j in all_jobs}:
            nominal = {j["seed"] for j in jobs("cosmos3", task, "iid")}
            noisy = {j["seed"] for j in jobs("cosmos3", task, "ood_camera")}
            self.assertEqual(nominal, noisy)
            self.assertEqual(len(nominal), 35)


if __name__ == "__main__":
    unittest.main()
