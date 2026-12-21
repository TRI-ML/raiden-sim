"""Task specs are data: they parse, validate, and reproduce the branch's layouts."""

import json
import math
import unittest
from pathlib import Path

from raiden_sim.taskspec import list_tasks, load_task, parse_task
from raiden_sim.world.layout import sample_layout

from ._common import bundle, need_bundle

STATION = {
    "work_surface_z": 0.755,
    # Branch constants: table rear edge 35 mm behind the left base, 0.381 half depth.
    "table": {"center_y": -0.5802 - 0.035 + 0.381, "half_size": [0.9144, 0.381, 0.02]},
    "arm_mounts": {
        "left": {
            "position": [-0.3048, -0.5802, 0.755],
            "quat_xyzw": [0, 0, 0.7071, 0.7071],
        },
        "right": {
            "position": [0.3052, -0.5802, 0.755],
            "quat_xyzw": [0, 0, 0.7071, 0.7071],
        },
    },
}
FIXTURES = Path(__file__).parent / "fixtures"
FIXTURE = json.loads((FIXTURES / "hang_mugs_seed7_branch.json").read_text())
#: HangMugs as the simulation branch laid it out (seeded regions), for the branch-parity tests.
BRANCH_TASK = FIXTURES / "hang_mugs_branch.yaml"


class TaskSpecTest(unittest.TestCase):
    def test_packaged_tasks_parse_and_place_every_object(self):
        self.assertEqual(
            {
                "pick_cube",
                "hang_mugs",
                "place_teabag_in_teapot",
                "sweep_beans",
                "make_coffee",
                "toast_bread",
                "clean_up_spill",
                "build_sprinkler",
                "sort_utensils",
                "bike_rotor_tool_use",
            },
            set(list_tasks()),
        )
        for name in list_tasks():
            task = load_task(name)
            self.assertEqual(len(task.sha256), 64)
            if task.layout.get("sampler") != "bank":  # banks: BankTasksTest
                poses = sample_layout(task.layout, STATION, seed=0)
                self.assertEqual(set(poses), {o.name for o in task.objects})

    def test_invalid_specs_are_rejected(self):
        base = {
            "schema": "raiden_sim.task/1",
            "name": "t",
            "station": "s",
            "robot": "r",
            "objects": {"a": {"asset": "x"}},
            "layout": {"sampler": "fixed", "poses": {"a": {"xy": [0, 0]}}},
        }
        parse_task(base)
        for broken in (
            {**base, "colour": 1},
            {**base, "objects": {"a": {"asset": "x", "kind": "floppy"}}},
            {**base, "objects": {"a": {"asset": "x", "primitive": {}}}},
            {**base, "gripper": {"grip": 3}},
            {**base, "physics": {"warp": True}},
            {**base, "layout": {"sampler": "fixed", "poses": {}}},
            {**base, "objects": {"a": {"asset": "x", "kind": "deformable"}}},
            {
                **base,
                "objects": {"a": {"kind": "field", "material": "coffee_spill/v4"}},
            },
            {**base, "objects": {"a": {"asset": "x", "material": "coffee_spill/v4"}}},
        ):
            with self.subTest(broken=sorted(broken)), self.assertRaises(ValueError):
                parse_task(broken)


@need_bundle
class BankTasksTest(unittest.TestCase):
    """Every bank task places every object from both of its banks."""

    def test_bank_tasks_place_every_object(self):
        for name in list_tasks():
            task = load_task(name)
            if task.layout.get("sampler") != "bank":
                continue
            for kind in ("id", "ood"):
                layout = {**task.layout, "bank": f"{name}_{kind}"}
                with self.subTest(task=name, bank=kind):
                    poses = sample_layout(layout, STATION, 0, bundle=bundle())
                    self.assertEqual(set(poses), {o.name for o in task.objects})
                    self.assertEqual(poses.condition["distribution"], kind)

    def test_banks_carry_only_what_the_loader_reads(self):
        from raiden_sim.world.layout import load_bank

        for name in list_tasks():
            task = load_task(name)
            if task.layout.get("sampler") != "bank":
                continue
            for kind in ("id", "ood"):
                bank, _ = load_bank(f"{name}_{kind}", bundle())
                with self.subTest(task=name, bank=kind):
                    self.assertEqual(
                        set(bank),
                        {
                            "schema",
                            "task",
                            "distribution",
                            "coordinate_frame",
                            "units",
                            "configurations",
                        },
                    )
                    self.assertEqual(bank["distribution"], kind)
                    # The 35 configurations the stations' evaluations ran, each with its seed.
                    self.assertEqual(len(bank["configurations"]), 35)
                    for c in bank["configurations"]:
                        self.assertLessEqual(set(c), {"id", "demo", "seed", "objects"})
                        self.assertEqual(c["seed"], int(c["id"].rsplit("-", 1)[1]) - 1)
                        for o in c["objects"]:
                            self.assertLessEqual(
                                set(o),
                                {"kind", "name", "T_base_object", "area_radius_m"},
                            )

    def test_a_bank_layout_needs_the_bundle(self):
        with self.assertRaises(ValueError):
            sample_layout(load_task("toast_bread").layout, STATION, 0)


class HangMugsLayoutTest(unittest.TestCase):
    """The simulation branch's seeded regions (tests/fixtures/hang_mugs_branch.yaml)."""

    def setUp(self):
        self.task = load_task(BRANCH_TASK)

    def test_seeded_sampling_reproduces_the_branch_layout(self):
        poses = sample_layout(self.task.layout, STATION, seed=FIXTURE["seed"])
        for name, expected in FIXTURE["objects"].items():
            position, _ = poses[name]
            self.assertLess(math.dist(position, expected["start"]), 1e-9, name)

    def test_every_layout_clears_table_edges_and_neighbours(self):
        placements = self.task.layout["placements"]
        clearance = self.task.layout["clearance"]
        for seed in range(200):
            poses = sample_layout(self.task.layout, STATION, seed)
            names = list(placements)
            for i, a in enumerate(names):
                xy = poses[a][0][:2]
                r = placements[a]["radius"]
                self.assertLessEqual(abs(xy[0]) + r + clearance, 0.9144 + 1e-12)
                for b in names[i + 1 :]:
                    gap = math.dist(xy, poses[b][0][:2]) - r - placements[b]["radius"]
                    self.assertGreaterEqual(gap, clearance - 1e-12, (seed, a, b))


@need_bundle
class HangMugsBankTest(unittest.TestCase):
    """hang_mugs on its ID bank: a second white mug where the configuration has one, and the mugs that start on a
    peg kept at their fitted pose on the tree."""

    def setUp(self):
        from raiden_sim.world.layout import load_bank

        self.task = load_task("hang_mugs")
        self.bank, _ = load_bank(self.task.layout["bank"], bundle())

    def test_every_configuration_places_its_mugs(self):
        surface = STATION["work_surface_z"]
        hung = 0
        for seed, configuration in enumerate(self.bank["configurations"]):
            poses = sample_layout(self.task.layout, STATION, seed, bundle=bundle())
            names = {o["name"] for o in configuration["objects"]}
            self.assertEqual(set(poses), {o.name for o in self.task.objects})
            self.assertEqual(
                poses.absent, set() if "white_2" in names else {"mug_white_2"}
            )
            self.assertEqual(poses.condition["configuration"], configuration["id"])
            hung += len(poses.hung)
            for name, (support, fitted_z) in poses.hung.items():
                self.assertEqual(support, "mug_tree")
                self.assertTrue(math.isfinite(fitted_z))
                self.assertGreater(
                    poses[name][0][2], surface + 0.03
                )  # kept, not dropped
                self.assertEqual(poses.supports[name], "mug_tree")
            for name in {"mug_tree", "mug_red", "mug_white", "mug_brown"} - set(
                poses.hung
            ):
                self.assertTrue(
                    math.isnan(poses[name][0][2]), name
                )  # rests on the table
        self.assertEqual(hung, 69)  # the mugs the ID bank has on a peg

    def test_a_missing_required_mug_is_an_error(self):
        layout = {
            **self.task.layout,
            "objects": {**self.task.layout["objects"], "mug_red": {"name": "red_9"}},
        }
        with self.assertRaises(ValueError):
            sample_layout(layout, STATION, 0, bundle=bundle())


@need_bundle
class BikeRotorBankTest(unittest.TestCase):
    """bike_rotor_tool_use: each IC's Crombie tool lies on the face its source demo shows (the black-taped head
    end), so a tool the bank has upside down starts upside down, at the bank's heading."""

    def test_every_tool_keeps_its_face_and_heading(self):
        import numpy as np
        from scipy.spatial.transform import Rotation

        from raiden_sim.world.layout import _base_to_world, load_bank

        task = load_task("bike_rotor_tool_use")
        world_from_base = _base_to_world(STATION, "left_arm_base")
        for bank_name in ("bike_rotor_tool_use_id", "bike_rotor_tool_use_ood"):
            layout = {**task.layout, "bank": bank_name}
            bank, _ = load_bank(layout["bank"], bundle())
            turned = 0
            for seed, configuration in enumerate(bank["configurations"]):
                (entry,) = [o for o in configuration["objects"] if o["kind"] == "tool"]
                R_bank = (world_from_base @ np.asarray(entry["T_base_object"]))[:3, :3]
                R = Rotation.from_quat(
                    sample_layout(layout, STATION, seed, bundle=bundle())["tool"][1]
                ).as_matrix()
                with self.subTest(bank=bank_name, ic=configuration["id"]):
                    # the same face down, resting flat, at the bank's heading
                    self.assertEqual(R[2, 2] < 0, R_bank[2, 2] < 0)
                    self.assertAlmostEqual(abs(R[2, 2]), 1.0, places=9)
                    heading = math.atan2(R[1, 0], R[0, 0])
                    self.assertAlmostEqual(
                        heading, math.atan2(R_bank[1, 0], R_bank[0, 0]), places=9
                    )
                turned += R[2, 2] < 0
            self.assertGreater(turned, 0, bank_name)

    def test_the_taped_end_lies_where_the_bank_has_it(self):
        """With the asset's ic_frame, its black-taped head end (its -y end) lies on the side of the shaft where the
        bank puts the tape (the fitter mesh's +y end), seen from above, in every IC."""
        import numpy as np
        from scipy.spatial.transform import Rotation

        from raiden_sim.world.layout import _base_to_world, ic_frames, load_bank

        task = load_task("bike_rotor_tool_use")
        frames = ic_frames(task, bundle())
        world_from_base = _base_to_world(STATION, "left_arm_base")
        for bank_name in ("bike_rotor_tool_use_id", "bike_rotor_tool_use_ood"):
            layout = {**task.layout, "bank": bank_name}
            bank, _ = load_bank(layout["bank"], bundle())
            for seed, configuration in enumerate(bank["configurations"]):
                (entry,) = [o for o in configuration["objects"] if o["kind"] == "tool"]
                R_bank = (world_from_base @ np.asarray(entry["T_base_object"]))[:3, :3]
                R = Rotation.from_quat(
                    sample_layout(
                        layout, STATION, seed, ic_frames=frames, bundle=bundle()
                    )["tool"][1]
                ).as_matrix()
                with self.subTest(bank=bank_name, ic=configuration["id"]):
                    # (shaft x taped end) . up: the bank's taped end is +y, the asset's -y
                    self.assertEqual(np.sign(-R[2, 2]), np.sign(R_bank[2, 2]))


if __name__ == "__main__":
    unittest.main()
