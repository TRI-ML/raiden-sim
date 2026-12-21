"""The deformable task pilots: they build, start at rest, stamp their inputs, and their parts work.

Acceptance gates borrowed from RoboSimStudio's ``ctl physics`` checks: a
placed and settled initial condition must be frozen (nothing moves more than
2 mm in the next second with the arms holding still), and grains stay on the
mat. MuJoCo 4.0.0's sparse Cholesky factorisation can be wrong
(google-deepmind/mujoco#3767); the pilots use sparse Jacobians, so each one is
checked against dense ones (to 1e-5) until a fixed MuJoCo is pinned.
"""

import dataclasses
import unittest
import warnings

import mujoco
import numpy as np

from raiden_sim.physics import Physics
from raiden_sim.taskspec import list_tasks, load_task
from raiden_sim.world.core import build_task_world
from raiden_sim.world.layout import ic_frames, sample_layout
from raiden_sim.world.placement import place

from ._common import bundle, need_bundle

PILOTS = [
    name
    for name in (
        "clean_up_spill",
        "sweep_beans",
        "toast_bread",
        "place_teabag_in_teapot",
    )
    if name in list_tasks()
]
FROZEN_MM = 2.0


def _world(name):
    task = load_task(name)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return task, build_task_world(task, bundle())


def _placed(task, world, seed):
    layout = sample_layout(
        task.layout,
        world.station,
        seed,
        ic_frames=ic_frames(task, bundle()),
        bundle=bundle(),
    )
    return layout, place(world, layout, world.home_qpos, seed=seed)


def _state(world, data, grains):
    """Every object's points: flex vertices, grains in play, body origins."""
    m = world.model
    mujoco.mj_kinematics(m, data)
    if m.nflex:
        mujoco.mj_flex(m, data)
    out = {}
    for name, parts in world.parts.items():
        if parts.kind == "deformable":
            start, count = m.flex_vertadr[parts.flex], m.flex_vertnum[parts.flex]
            out[name] = data.flexvert_xpos[start : start + count].copy()
        elif parts.kind == "granular":
            out[name] = data.xpos[parts.grains[: grains[name]]].copy()
        elif parts.body >= 0:
            out[name] = data.xpos[parts.body][None].copy()
    return out


@need_bundle
class PilotTest(unittest.TestCase):
    def test_model_hash_is_stable_and_independent_of_the_layout(self):
        for name in PILOTS:
            with self.subTest(task=name):
                task, world = _world(name)
                _, again = _world(name)
                digest = world.provenance["model_sha256"]
                self.assertEqual(len(digest), 64)
                self.assertEqual(digest, again.provenance["model_sha256"])
                for obj in task.objects:
                    if obj.material:
                        stamp = world.provenance["materials"][obj.name]
                        self.assertEqual(stamp["ref"], obj.material)
                        self.assertEqual(len(stamp["sha256"]), 64)

    def test_settled_initial_conditions_are_frozen(self):
        for name in PILOTS:
            task, world = _world(name)
            for seed in (0, 3, 11):
                with self.subTest(task=name, seed=seed):
                    _, placed = _placed(task, world, seed)
                    physics = Physics(world, realtime=False)
                    physics.reset(placed.qpos, placed.mocap)  # places and settles
                    before = _state(world, physics.data, placed.grains)
                    for _ in range(100):  # 1 s with the arms holding home
                        physics.step()
                    after = _state(world, physics.data, placed.grains)
                    self.assertTrue(np.isfinite(physics.data.qpos).all())
                    for obj, points in before.items():
                        moved = 1e3 * np.linalg.norm(after[obj] - points, axis=1).max()
                        self.assertLess(moved, FROZEN_MM, f"{obj} moved {moved:.2f} mm")

    def test_sparse_jacobians_match_dense(self):
        for name in PILOTS:
            with self.subTest(task=name):
                task, world = _world(name)
                _, placed = _placed(task, world, 5)
                m = world.model
                runs = []
                for jacobian in (
                    mujoco.mjtJacobian.mjJAC_SPARSE,
                    mujoco.mjtJacobian.mjJAC_DENSE,
                ):
                    saved, m.opt.jacobian = m.opt.jacobian, jacobian
                    try:
                        physics = Physics(world, realtime=False)
                        physics.reset(placed.qpos, placed.mocap)
                        for _ in range(30):
                            physics.step()
                        runs.append(physics.data.qpos.copy())
                    finally:
                        m.opt.jacobian = saved
                # Solver tolerance leaves ~1e-6 after the 1 s settle; the 4.0.0 bug gives
                # wrong accelerations, i.e. a visible divergence.
                np.testing.assert_allclose(runs[0], runs[1], atol=1e-5)


@need_bundle
class SkinTest(unittest.TestCase):
    """Bread and tea bag are drawn with their visual meshes, deformed as their flexes are."""

    def test_skins_follow_their_flex(self):
        from raiden_sim.world.objects import _lattice_weights, _spline_weights

        for name, obj in (
            ("toast_bread", "bread"),
            ("place_teabag_in_teapot", "teabag"),
        ):
            if name not in PILOTS:
                continue
            with self.subTest(task=name):
                task, world = _world(name)
                m, parts = world.model, world.parts[obj]
                self.assertEqual(
                    m.flex_group[parts.flex], 3
                )  # the coarse surface is hidden
                skin = next(
                    s for s in range(m.nskin) if m.skin(s).name == f"{obj}/skin"
                )
                d = mujoco.MjData(m)
                mujoco.mj_kinematics(m, d)
                mujoco.mj_flex(m, d)
                bodies = m.flex_nodebodyid[
                    m.flex_nodeadr[parts.flex] : m.flex_nodeadr[parts.flex]
                    + m.flex_nodenum[parts.flex]
                ]
                nodes = d.xpos[bodies].copy()
                start, count = m.flex_vertadr[parts.flex], m.flex_vertnum[parts.flex]
                weights = _lattice_weights(
                    nodes, d.flexvert_xpos[start : start + count]
                )
                # Squeeze it: every node moves differently.
                d.qpos[parts.node_qpos.ravel()] += np.random.default_rng(0).normal(
                    0, 0.004, parts.node_qpos.size
                )
                mujoco.mj_kinematics(m, d)
                mujoco.mj_flex(m, d)
                # The weights are MuJoCo's own interpolation of the flex ...
                np.testing.assert_allclose(
                    weights @ d.xpos[bodies],
                    d.flexvert_xpos[start : start + count],
                    atol=1e-8,
                )
                # ... and the skin, bound to the same nodes, moves with them.
                scene = mujoco.MjvScene(m, 20000)
                mujoco.mjv_updateScene(
                    m,
                    d,
                    mujoco.MjvOption(),
                    mujoco.MjvPerturb(),
                    mujoco.MjvCamera(),
                    mujoco.mjtCatBit.mjCAT_ALL,
                    scene,
                )
                a, n = m.skin_vertadr[skin], m.skin_vertnum[skin]
                drawn = np.asarray(scene.skinvert).reshape(-1, 3)[a : a + n]
                rest = m.skin_vert[a : a + n]
                # a material with skin_smooth (bread_slice/v10) draws the Catmull-Rom surface through the same nodes
                smooth = bool(task.materials()[obj].params.get("skin_smooth", False))
                expected = (_spline_weights if smooth else _lattice_weights)(
                    nodes, rest
                ) @ d.xpos[bodies]
                np.testing.assert_allclose(drawn, expected, atol=1e-5)


@need_bundle
@unittest.skipUnless("toast_bread" in PILOTS, "no toast_bread task")
class GripperDriveTest(unittest.TestCase):
    """The measured station gripper: closes at most at max_speed, squeezes at most squeeze_n."""

    def test_free_closing_speed_and_force_bound(self):
        task, world = _world("toast_bread")
        gripper = task.gripper
        physics = Physics(world, realtime=False)
        physics.reset()
        port, idx = physics.ports["left"], world.arms["left"]
        target = port.measured()[0].copy()
        target[6] = 0.0
        port.command(target)
        opening, force = [], []
        for _ in range(60):  # 0.6 s
            physics.step()
            opening.append(port.measured()[0][6])
            force.append(abs(physics.data.actuator_force[idx.actuators[6]]))
        speed = np.max(-np.diff(opening)) / physics.control_dt
        self.assertLess(speed, 1.15 * gripper["max_speed"])  # one tick of servo lag
        self.assertGreater(
            speed, 0.8 * gripper["max_speed"]
        )  # the free close is speed-limited
        # The YAM-Pro's Fin-Ray hulls meet at 3.9% of travel (1.8 mm apart); the
        # station's fingers close to 1.1-1.6% on nothing (demos' follower gripper).
        self.assertLess(opening[-1], 0.045)
        self.assertLessEqual(max(force), 2 * gripper["squeeze_n"] + 1e-6)


@need_bundle
@unittest.skipUnless("toast_bread" in PILOTS, "no toast_bread task")
class FrictionSheetTest(unittest.TestCase):
    """gripper finray_sheet_friction / finray_tpu_friction: a friction sheet on each finger's inner face, bare TPU
    elsewhere."""

    def test_each_pad_gets_a_sheet_and_its_tpu_friction(self):
        task = load_task("toast_bread")
        gripper = {
            **task.gripper,
            "finray_sheet_friction": 1.2,
            "finray_tpu_friction": 0.4,
            "torsional_friction": 0.02,
        }
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            world = build_task_world(
                dataclasses.replace(task, gripper=gripper), bundle()
            )
            plain = build_task_world(task, bundle())
        m = world.model
        names = [m.geom(g).name for g in range(m.ngeom)]
        sheets = [g for g, n in enumerate(names) if n.endswith("_friction_sheet")]
        pads = [g for g, n in enumerate(names) if n.endswith("_grip_pad")]
        self.assertEqual(len(sheets), 2 * len(world.robot["finger_pad_bodies"]))
        self.assertEqual(len(pads), len(sheets))
        for g in sheets:
            self.assertAlmostEqual(m.geom_friction[g, 0], 1.2)
            self.assertAlmostEqual(m.geom_friction[g, 1], 0.02)
            self.assertEqual(m.geom_priority[g], 2)
            self.assertTrue(m.geom_contype[g] or m.geom_conaffinity[g])
        for g in pads:
            self.assertFalse(m.geom_contype[g] or m.geom_conaffinity[g])
        self.assertFalse(
            [
                n
                for n in (plain.model.geom(g).name for g in range(plain.model.ngeom))
                if n.endswith(("_friction_sheet", "_grip_pad"))
            ]
        )


@need_bundle
@unittest.skipUnless("toast_bread" in PILOTS, "no toast_bread task")
class CommandDelayTest(unittest.TestCase):
    """The followers act on a command physics.command_delay_s after it is given."""

    def test_a_step_command_reaches_the_actuator_after_the_delay(self):
        task, world = _world("toast_bread")
        physics = Physics(world, realtime=False)
        physics.reset()
        delay = physics.command_delay
        self.assertEqual(
            delay,
            round(task.effective_physics()["command_delay_s"] / physics.control_dt),
        )
        self.assertGreater(delay, 0)
        port, idx = physics.ports["left"], world.arms["left"]
        target = port.measured()[0].copy()
        target[0] += 0.2
        port.command(target)
        ctrl = []
        for _ in range(delay + 2):
            physics.step()
            ctrl.append(physics.data.ctrl[idx.actuators[0]])
        np.testing.assert_allclose(ctrl[:delay], ctrl[0])  # still the old command
        self.assertAlmostEqual(ctrl[delay], target[0], places=6)


@need_bundle
@unittest.skipUnless("sweep_beans" in PILOTS, "no sweep_beans task")
class GrainsTest(unittest.TestCase):
    def test_beans_scatter_in_their_area_on_the_mat_and_extras_wait_parked(self):
        task, world = _world("sweep_beans")
        lo, hi = world.materials["beans"].params["count"]
        mat = world.parts["mat"]
        for seed in range(4):
            layout, placed = _placed(task, world, seed)
            count = placed.grains["beans"]
            self.assertTrue(lo <= count <= hi)
            physics = Physics(world, realtime=False)
            physics.reset(placed.qpos, placed.mocap)
            data, beans = physics.data, world.parts["beans"]
            centre, radius = placed.areas["beans"]
            xy = data.xpos[beans.grains[:count], :2]
            self.assertLess(
                np.linalg.norm(xy - centre[:2], axis=1).max(), radius + 0.01
            )
            # On the mat's floor (6 mm above its origin), not on the table or the rim.
            mat_z = data.xpos[mat.body][2]
            z = data.xpos[beans.grains[:count], 2] - mat_z
            self.assertTrue(np.all((z > 0.004) & (z < 0.02)), z)
            parked = beans.grain_geoms[count:]
            self.assertTrue(np.all(world.model.geom_contype[parked] == 0))

    def test_v2_beans_scatter_in_the_disc_they_drew(self):
        from raiden_sim.world.materials import load_material

        task = load_task("sweep_beans")
        material = load_material("pinto_beans/v2")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            world = build_task_world(task, bundle(), materials={"beans": material})
        (_, lo, _), (_, _, hi) = material.params["radius_mix"]
        for seed in range(4):
            layout, placed = _placed(task, world, seed)
            count = placed.grains["beans"]
            self.assertTrue(14 <= count <= 18)
            centre, radius = placed.areas["beans"]
            self.assertTrue(lo <= radius <= hi, radius)
            self.assertLess(
                np.linalg.norm(centre[:2] - np.asarray(layout["beans"][0][:2])), 0.1
            )
            xy = placed.qpos[
                [
                    world.parts["beans"].grain_qpos[i] + j
                    for i in range(count)
                    for j in (0, 1)
                ]
            ].reshape(-1, 2)
            self.assertLess(
                np.linalg.norm(xy - centre[:2], axis=1).max(), radius + 1e-9
            )


@need_bundle
@unittest.skipUnless("clean_up_spill" in PILOTS, "no clean_up_spill task")
class SpillTest(unittest.TestCase):
    def test_a_towel_pressed_onto_the_spill_takes_it_up_and_volume_is_conserved(self):
        from raiden_sim.world.spill import SpillField

        task, world = _world("clean_up_spill")
        layout = sample_layout(
            task.layout,
            world.station,
            0,
            ic_frames=ic_frames(task, bundle()),
            bundle=bundle(),
        )
        centre = layout["spill"][0]
        layout["towel"] = ((centre[0], centre[1], float("nan")), layout["towel"][1])
        placed = place(world, layout, world.home_qpos, seed=0)
        physics = Physics(world, realtime=False)
        spill = SpillField(world, "spill")
        spill.reset(placed, *placed.areas["spill"], seed=0)
        physics.on_step.append(spill.step)
        physics.reset(placed.qpos, placed.mocap)
        start = spill.summary()
        towel, m, d = world.parts["towel"], world.model, physics.data
        dofs = m.jnt_dofadr[np.searchsorted(m.jnt_qposadr, towel.node_qpos)]
        for _ in range(100):  # press the towel down and drag it along +x for 1 s
            d.qfrc_applied[:] = 0
            d.qfrc_applied[dofs[:, 0]] = 0.02
            d.qfrc_applied[dofs[:, 2]] = -0.02
            physics.step()
        end = spill.summary()
        self.assertGreater(end["cloth_ml"], 1.0)
        self.assertLess(end["remaining_ml"], start["remaining_ml"] - 1.0)
        self.assertAlmostEqual(
            end["remaining_ml"] + end["cloth_ml"], start["initial_ml"], places=2
        )
        self.assertFalse(end["clean"])

    def _puddle(self, params, seed):
        from raiden_sim.world.materials import load_material, parse_material
        from raiden_sim.world.spill import SpillField

        task = load_task("clean_up_spill")
        # coffee_spill/v4 with the layout's disc for the puddle (no drawn size, shape, shift or film)
        base = {
            **load_material("coffee_spill/v4").params,
            "radius_lognormal": None,
            "harmonics": None,
            "centre_jitter": 0.0,
            "film_mm": None,
        }
        material = parse_material(
            {
                "schema": "raiden_sim.material/1",
                "name": "coffee_spill",
                "version": 4,
                "model": "spill_field",
                "status": "prior",
                "params": {**base, **params},
            }
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            world = build_task_world(task, bundle(), materials={"spill": material})
        layout, placed = _placed(task, world, seed)
        spill = SpillField(world, "spill")
        spill.reset(placed, *placed.areas["spill"], seed=seed)
        return spill

    def test_default_harmonics_are_the_explicit_ones(self):
        caps = [[k, 0.35 / k] for k in (2, 3, 5)]
        for seed in range(3):
            a, b = self._puddle({}, seed), self._puddle({"harmonics": caps}, seed)
            np.testing.assert_array_equal(a.liquid, b.liquid)

    def test_v4_puddles_are_the_drawn_size_and_hold_a_film(self):
        from raiden_sim.world.materials import load_material

        p = dict(load_material("coffee_spill/v4").params)
        _, _, lo, hi = p["radius_lognormal"]
        f_lo, f_hi = p["film_mm"]
        for seed in range(6):
            spill = self._puddle(p, seed)
            wet = spill.liquid > 0
            area = float(wet.sum() * spill.cell.prod())
            r_eq = (area / np.pi) ** 0.5
            self.assertTrue(
                lo - 0.004 <= r_eq <= hi + 0.004, r_eq
            )  # one 4 mm cell of rasterisation
            depth_mm = spill.initial_ml * 1e-6 / area * 1e3
            self.assertTrue(f_lo - 1e-6 <= depth_mm <= f_hi + 1e-6, depth_mm)


if __name__ == "__main__":
    unittest.main()
