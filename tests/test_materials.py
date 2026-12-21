"""Materials are versioned data: they parse, match their file names, and their physics never changes once locked."""

import json
import unittest

import yaml

from raiden_sim.taskspec import list_tasks, load_task
from raiden_sim.world.materials import (
    MODELS,
    load_material,
    lock,
    material_files,
    parse_material,
    physics_sha256,
)


class MaterialFilesTest(unittest.TestCase):
    def test_every_material_parses_under_its_own_name_and_version(self):
        files = material_files()
        self.assertTrue(files)
        for ref, path in files.items():
            material = load_material(ref)
            self.assertEqual(material.ref, ref)
            self.assertEqual(
                material.sha256, physics_sha256(yaml.safe_load(path.read_text()))
            )
            self.assertIn(material.model, MODELS)

    def test_locked_versions_are_unchanged(self):
        files = material_files()
        for ref, digest in lock().items():
            with self.subTest(ref=ref):
                self.assertIn(ref, files, "a locked material was deleted")
                self.assertEqual(
                    physics_sha256(yaml.safe_load(files[ref].read_text())),
                    digest,
                    "a released material's physics changed: add a new version instead",
                )

    def test_notes_are_not_physics(self):
        data = yaml.safe_load(material_files()["teabag/v6"].read_text())
        reworded = {**data, "summary": "reworded", "basis": {}, "fit": None}
        self.assertEqual(physics_sha256(reworded), physics_sha256(data))
        changed = {**data, "params": {**data["params"], "young": 1.0}}
        self.assertNotEqual(physics_sha256(changed), physics_sha256(data))

    def test_every_material_a_task_pins_is_locked(self):
        locked = lock()
        for name in list_tasks():
            try:
                task = load_task(name)
            except Exception:  # tasks needing a local bundle are tested elsewhere
                continue
            for obj in task.objects:
                if obj.material:
                    self.assertIn(obj.material, locked, f"{name}: {obj.material}")

    def test_invalid_materials_are_rejected(self):
        base = {
            "schema": "raiden_sim.material/1",
            "name": "m",
            "version": 1,
            "model": "flex_volume",
            "status": "prior",
            "params": {"young": 1e4},
            "basis": {"young": "a guess"},
        }
        parse_material(base)
        for broken in (
            {**base, "colour": "red"},
            {**base, "model": "jelly"},
            {**base, "status": "maybe"},
            {**base, "params": {"youngs": 1e4}},
            {**base, "basis": {"poisson": "explains an unset value"}},
            {**base, "status": "fitted"},  # fitted without saying how
        ):
            with self.subTest(broken=json.dumps(broken, sort_keys=True)[:60]):
                with self.assertRaises(ValueError):
                    parse_material(broken)

    def test_defaults_fill_unset_parameters(self):
        material = parse_material(
            {
                "schema": "raiden_sim.material/1",
                "name": "m",
                "version": 1,
                "model": "granular",
                "status": "prior",
                "params": {"variants": ["pinto_bean"]},
            }
        )
        self.assertEqual(set(material.params), set(MODELS["granular"]))


class GrainAreaTest(unittest.TestCase):
    """pinto_beans/v2 draws each episode's scatter disc; without radius_mix the layout's area is kept, and the
    random stream untouched."""

    def test_without_radius_mix_the_layout_area_is_kept_and_nothing_drawn(self):
        import random

        from raiden_sim.world.placement import _grain_area

        params = {
            **load_material("pinto_beans/v2").params,
            "radius_mix": None,
            "centre_jitter": 0.0,
        }
        rng, ref = random.Random(7), random.Random(7)
        centre, radius = _grain_area(params, (0.3, -0.3, 0.02), 0.12, rng)
        self.assertEqual(list(centre), [0.3, -0.3, 0.02])
        self.assertEqual(radius, 0.12)
        self.assertEqual(rng.random(), ref.random())

    def test_v2_draws_heaps_and_scatters_around_a_jittered_centre(self):
        import random

        import numpy as np

        from raiden_sim.world.placement import _grain_area

        params = load_material("pinto_beans/v2").params
        rng = random.Random(0)
        draws = [_grain_area(params, (0.3, -0.3, 0.02), 0.12, rng) for _ in range(4000)]
        radii = np.array([r for _, r in draws])
        shifts = np.array([c[:2] - (0.3, -0.3) for c, _ in draws])
        (w, lo1, hi1), (_, lo2, hi2) = params["radius_mix"]
        self.assertTrue(
            np.all(
                ((radii >= lo1) & (radii <= hi1)) | ((radii >= lo2) & (radii <= hi2))
            )
        )
        self.assertAlmostEqual(float((radii <= hi1).mean()), w, delta=0.03)
        np.testing.assert_allclose(shifts.std(0), params["centre_jitter"], rtol=0.08)
        self.assertTrue(all(c[2] == 0.02 for c, _ in draws))


if __name__ == "__main__":
    unittest.main()
