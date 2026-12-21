"""The compiled world: parity with the branch, cameras, arms, and kinematics."""

import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import mujoco
import numpy as np

from raiden_sim.taskspec import list_tasks, load_task
from raiden_sim.world.core import build_world
from raiden_sim.world.layout import ic_frames, sample_layout

from ._common import bundle, need_bundle

CAMERAS = {"scene_camera", "ego_camera", "left_wrist_camera", "right_wrist_camera"}


def world_for(name, seed=0, **kwargs):
    task = load_task(name)
    station = bundle().component("stations", task.station).meta
    layout = sample_layout(
        task.layout, station, seed, ic_frames=ic_frames(task, bundle()), bundle=bundle()
    )
    return build_world(task, bundle(), layout, **kwargs)


def pose(data, body):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = data.xmat[body].reshape(3, 3), data.xpos[body]
    return T


def rigid(entry):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = entry["rotation_matrix"], entry["translation_vector"]
    return T


@need_bundle
class WorldTest(unittest.TestCase):
    def test_every_task_compiles_with_the_yam_pro_and_four_cameras(self):
        for name in list_tasks():
            world = world_for(name)
            self.assertEqual(world.provenance["robot"]["id"], "yam_pro_finray")
            self.assertEqual(set(world.arms), {"left", "right"})
            self.assertEqual(set(world.cameras), CAMERAS)
            self.assertEqual(world.model.ncam, 4)

    def test_gripper_solimp_takes_a_number_or_an_impedance_ramp(self):
        import dataclasses

        def finger_solimp(gripper_solimp):
            task = load_task("sort_utensils")
            task = dataclasses.replace(
                task, gripper={**task.gripper, "solimp": gripper_solimp}
            )
            station = bundle().component("stations", task.station).meta
            layout = sample_layout(
                task.layout,
                station,
                0,
                ic_frames=ic_frames(task, bundle()),
                bundle=bundle(),
            )
            m = build_world(task, bundle(), layout).model
            fingers = [
                g
                for g in range(m.ngeom)
                if any(
                    k in (m.geom(g).name or "")
                    for k in ("friction_sheet", "finray_mated_collision")
                )
            ]
            self.assertTrue(fingers)
            return np.array([m.geom_solimp[g] for g in fingers])

        hard = finger_solimp(
            0.99
        )  # the tasks' default: as hard at first touch as when pressed
        np.testing.assert_allclose(hard[:, :2], 0.99)
        ramp = finger_solimp(
            [0.6, 0.99, 0.0005]
        )  # soft at first touch, full stiffness 0.5 mm in
        np.testing.assert_allclose(
            ramp[:, :3], np.tile([0.6, 0.99, 0.0005], (len(ramp), 1))
        )
        np.testing.assert_allclose(
            ramp[:, 3:], hard[:, 3:]
        )  # midpoint and power untouched
        with self.assertRaises(ValueError):
            finger_solimp([0.6])

    def test_the_gripper_has_full_travel(self):
        pro = world_for("hang_mugs").arms["left"]
        self.assertAlmostEqual(pro.finger_open - pro.finger_closed, 0.0475)

    def test_the_wrist_reaches_the_stations_pitch_without_hitting_its_own_links(self):
        # Joints 1-6 (rad) at the steepest wrist pitch of real BuildSprinkler rollouts (the hand holding the
        # sprinkler body upright). The real arm was there, so its own links cannot touch; the convex link hulls
        # met at |joint5| ~ 1.0-1.3 (world._WRIST_HULL_PAIRS).
        poses = {
            "right": [
                [-0.039, 1.994, 0.876, 0.229, -1.549, -0.837],
                [0.144, 1.882, 1.103, -0.416, -1.474, -1.336],
                [0.250, 2.118, 1.118, -0.138, -1.549, -0.989],
            ],
            "left": [
                [-0.252, 2.627, 2.098, -1.622, 1.546, 1.895],
                [-0.124, 2.385, 1.289, 1.185, 1.570, -0.190],
                [-0.300, 2.313, 1.644, -0.633, 1.469, 1.218],
            ],
        }
        world = world_for("build_sprinkler")
        model, data = world.model, mujoco.MjData(world.model)
        for side, rows in poses.items():
            wrist = model.body(f"{side}/link_6").id
            links = {model.body(f"{side}/link_4").id, model.body(f"{side}/link_3").id}
            for q in rows:
                mujoco.mj_resetData(model, data)
                data.qpos[world.arms[side].qpos[:6]] = q
                mujoco.mj_forward(model, data)
                pairs = {
                    frozenset(
                        (
                            int(model.geom_bodyid[c.geom[0]]),
                            int(model.geom_bodyid[c.geom[1]]),
                        )
                    )
                    for c in data.contact[: data.ncon]
                }
                for link in links:
                    self.assertNotIn(
                        frozenset((wrist, link)),
                        pairs,
                        (side, q, model.body(link).name),
                    )

    def test_pro_links_render_as_white_shells_on_black_housings(self):
        world = world_for("pick_cube")
        model = world.model
        meta = bundle().component("robots", "yam_pro_finray").meta
        palette = meta["render"]["materials"]
        for link in ("link_2", "link_3"):
            shell = model.geom(f"left/{link}_visual_0_0")
            housing = model.geom(f"left/{link}_visual_0_1")
            self.assertEqual(model.material(shell.matid[0]).name, "left/white")
            self.assertEqual(model.material(housing.matid[0]).name, "left/black")
            np.testing.assert_allclose(
                model.mat_rgba[shell.matid[0]], palette["white"]["rgba"]
            )
            # Visual only: render meshes never collide or carry mass.
            self.assertEqual(int(shell.contype[0]) + int(shell.conaffinity[0]), 0)
        # Collision geometry is the source MJCF's, untouched.
        self.assertIn(
            "left/link_2_visual_0_collision",
            [model.geom(i).name for i in range(model.ngeom)],
        )

    def test_hang_mugs_hung_mugs_start_clear_of_the_tree(self):
        """A mug that starts on a peg is not inside the tree (fitted poses can put a hung mug 5-12 mm into the tree's
        collision hulls, and the settle would throw it off its peg). Every bank IC, both banks: no contact between a
        hung mug and the tree or a mug placed before it deeper than CLEAR_TOL, and each moved less than CLEAR_MAX
        from its fitted pose."""
        from raiden_sim.world.layout import load_bank
        from raiden_sim.world.placement import CLEAR_MAX, CLEAR_TOL, place

        task = load_task("hang_mugs")
        station = bundle().component("stations", task.station).meta
        frames = ic_frames(task, bundle())
        world = world_for("hang_mugs", seed=0)
        model = world.model
        mugs = {
            world.parts[n].body: n
            for n in ("mug_red", "mug_white", "mug_white_2", "mug_brown")
        }
        tree = world.parts["mug_tree"].body
        root = lambda g: int(model.body_rootid[model.geom_bodyid[g]])  # noqa: E731
        for bank in ("hang_mugs_id", "hang_mugs_ood"):
            n = len(load_bank(bank, bundle())[0]["configurations"])
            for i in range(n):
                layout = sample_layout(
                    {**task.layout, "bank": bank},
                    station,
                    i,
                    ic_frames=frames,
                    bundle=bundle(),
                )
                placed = place(world, layout, world.home_qpos, seed=i)
                data = mujoco.MjData(model)
                data.qpos[:] = placed.qpos
                mujoco.mj_fwdPosition(model, data)
                hung = {world.parts[name].body for name in layout.hung}
                for k in range(data.ncon):
                    c = data.contact[k]
                    a, b = root(c.geom1), root(c.geom2)
                    if (
                        {a, b} & hung
                        and ({a, b} - hung) <= ({tree} | set(mugs))
                        and a != b
                    ):
                        self.assertGreater(
                            c.dist,
                            -CLEAR_TOL - 1e-4,
                            f"{bank} IC {i}: {mugs.get(a, 'tree')} / {mugs.get(b, 'tree')}",
                        )
                for name, shift in placed.cleared.items():
                    self.assertLess(
                        float(np.linalg.norm(shift)),
                        CLEAR_MAX,
                        f"{bank} IC {i}: {name}",
                    )

    def test_hang_mugs_parks_a_missing_mug_and_keeps_hung_mugs_on_the_tree(self):
        from raiden_sim.world.placement import place

        task = load_task("hang_mugs")
        station = bundle().component("stations", task.station).meta
        frames = ic_frames(task, bundle())
        from raiden_sim.world.layout import load_bank

        # The first IC has no second white mug (white_2), so it is parked. The bank's first IC that has one checks
        # that the parked mug plays again.
        bank, _ = load_bank(task.layout["bank"], bundle())

        def names(c):
            return {o["name"] for o in c["objects"]}

        self.assertNotIn("white_2", names(bank["configurations"][0]))
        two_whites = next(
            (i for i, c in enumerate(bank["configurations"]) if "white_2" in names(c)),
            None,
        )
        world = world_for("hang_mugs", seed=0)
        model, data = world.model, mujoco.MjData(world.model)
        parked = world.parts["mug_white_2"].body
        geoms = np.flatnonzero(model.body_rootid[model.geom_bodyid] == parked)
        # the absent mug compiles at its parking spot, not at a NaN pose (which poisons every body's weights)
        self.assertTrue(
            np.isfinite(model.dof_invweight0).all() and np.isfinite(model.qpos0).all()
        )
        data.qpos[:] = world.home_qpos
        mujoco.mj_forward(model, data)
        self.assertTrue(np.isfinite(data.qacc).all())
        mujoco.mj_step(model, data, nstep=50)
        self.assertEqual(data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number, 0)
        data.qpos[:] = world.home_qpos
        data.qvel[:] = 0
        mujoco.mj_forward(model, data)
        surface = station["work_surface_z"]
        self.assertLess(data.xpos[parked][2], surface - 0.3)
        self.assertFalse(
            (model.geom_contype[geoms] | model.geom_conaffinity[geoms]).any()
        )
        self.assertEqual(model.body_gravcomp[parked], 1.0)
        layout = sample_layout(
            task.layout, station, 0, ic_frames=frames, bundle=bundle()
        )
        self.assertEqual(set(layout.hung), {"mug_white", "mug_brown"})
        from raiden_sim.world.placement import CLEAR_MAX

        replaced = place(world, layout, world.home_qpos)
        tree = world.objects["mug_tree"]
        for name, (_, tree_fitted) in layout.hung.items():
            # on its peg: the fitted height above the tree, wherever the tree came to rest, plus the few millimetres
            # placement moved it to clear the peg's collision hull (placement._clear)
            shift = replaced.cleared.get(name, np.zeros(3))
            self.assertLess(float(np.linalg.norm(shift)), CLEAR_MAX, name)
            above = data.xpos[world.objects[name]][2] - data.xpos[tree][2]
            self.assertAlmostEqual(
                above, layout[name][0][2] - tree_fitted + shift[2], places=9, msg=name
            )
        self.assertLess(
            abs(data.xpos[world.objects["mug_red"]][2] - surface), 0.02
        )  # on the table
        # the same world placed for an IC with white_2: the parked mug plays again, contacts as that IC compiles
        with self.subTest("a parked mug plays again"):
            if two_whites is None:
                self.skipTest("no IC in the bank has a second white mug")
            compiled = world_for("hang_mugs", seed=two_whites).model
            placed = place(
                world,
                sample_layout(
                    task.layout, station, two_whites, ic_frames=frames, bundle=bundle()
                ),
                world.home_qpos,
            )
            np.testing.assert_array_equal(model.geom_contype, compiled.geom_contype)
            np.testing.assert_array_equal(
                model.geom_conaffinity, compiled.geom_conaffinity
            )
            np.testing.assert_array_equal(model.body_gravcomp, compiled.body_gravcomp)
            data.qpos[:] = placed.qpos
            mujoco.mj_forward(model, data)
            self.assertGreater(data.xpos[parked][2], surface - 0.01)

    def test_masses_come_from_the_object_records(self):
        world = world_for("hang_mugs")
        for obj in world.task.objects:
            record = bundle().component("objects", obj.asset).meta
            body = world.objects[obj.name]
            self.assertAlmostEqual(
                world.model.body_subtreemass[body], record["mass_kg"], places=6
            )

    def test_sim_arms_track_raidens_kinematic_model_after_calibration(self):
        """Pins how far each sim arm drifts from Raiden's FK (i2rt YAM).

        Raiden computes wrist-camera poses as FK(q) @ hand-eye, with the
        hand-eye fixed at the wrist-calibration pose. What matters is how far
        the true grasp frame moves relative to Raiden's as the arm leaves that
        pose: the YAM-Pro stays within a few millimetres.
        """
        from raiden_sim.world.station import WRIST_CALIBRATION_JOINTS, raiden_grasp_fk

        fk = raiden_grasp_fk()
        q0 = np.asarray(WRIST_CALIBRATION_JOINTS["left"])
        point = np.array([0.0, 0.0, 0.15, 1.0])  # 15 cm in front of the grasp site
        for robot, bound in (("yam_pro_finray", 0.006),):
            world = world_for("pick_cube", robot=robot)
            model, data = world.model, mujoco.MjData(world.model)
            base = world.arms["left"].base_body
            site = model.site("left/grasp_site").id

            def offset(q):
                data.qpos[world.arms["left"].qpos[:6]] = q
                mujoco.mj_kinematics(model, data)
                T = np.eye(4)
                T[:3, :3] = data.site_xmat[site].reshape(3, 3)
                T[:3, 3] = data.site_xpos[site]
                return np.linalg.inv(fk(q)) @ np.linalg.inv(pose(data, base)) @ T

            reference = offset(q0)
            rng = np.random.default_rng(0)
            worst = max(
                float(
                    np.linalg.norm(
                        (offset(q0 + rng.uniform(-0.6, 0.6, 6)) - reference) @ point
                    )
                )
                for _ in range(200)
            )
            with self.subTest(robot=robot):
                self.assertLess(worst, bound, f"{robot}: {worst * 1000:.1f} mm")


class CameraProjectionTest(unittest.TestCase):
    def test_rendered_point_lands_where_opencv_projects_it(self):
        os.environ.setdefault("MUJOCO_GL", "cgl" if sys.platform == "darwin" else "egl")
        from scipy.spatial.transform import Rotation

        from raiden_sim.world.core import _add_camera

        W, H = 640, 360
        K = np.array([[372.0, 0, 301.3], [0, 372.0, 192.6], [0, 0, 1]])  # off centre
        world_from_camera = np.eye(4)
        world_from_camera[:3, :3] = Rotation.from_euler(
            "xyz", [170, 12, -25], degrees=True
        ).as_matrix()
        world_from_camera[:3, 3] = [0.2, -0.1, 1.1]
        point = world_from_camera @ np.array([0.06, -0.04, 0.7, 1.0])
        spec = mujoco.MjSpec()
        spec.visual.global_.offwidth, spec.visual.global_.offheight = W, H
        spec.worldbody.add_light(
            pos=world_from_camera[:3, 3], dir=world_from_camera[:3, 2]
        )
        spec.worldbody.add_geom(
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=(0.003, 0, 0),
            pos=point[:3],
            rgba=(1, 0, 0, 1),
        )
        _add_camera(spec.worldbody, "c", world_from_camera, K, W, H)
        model = spec.compile()
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        with mujoco.Renderer(model, height=H, width=W) as renderer:
            renderer.update_scene(data, camera="c")
            image = renderer.render().astype(float)
        weight = np.clip(image[..., 0] - image[..., 1], 0, None)
        ys, xs = np.mgrid[0:H, 0:W]
        rendered = np.array([(weight * xs).sum(), (weight * ys).sum()]) / weight.sum()
        local = np.linalg.inv(world_from_camera) @ point
        expected = (K @ (local[:3] / local[2]))[:2]
        np.testing.assert_allclose(rendered, expected, atol=0.3)


@need_bundle
class CachedBundleTest(unittest.TestCase):
    def test_bundle_behind_extensionless_symlinks_loads(self):
        """The Hugging Face cache links every file to a blob without extension."""
        from raiden_sim.assets import open_bundle

        source = bundle().root
        with tempfile.TemporaryDirectory() as directory:
            root, blobs = Path(directory) / "snapshot", Path(directory) / "blobs"
            blobs.mkdir()
            manifest = json.loads((source / "manifest.json").read_text())
            for relative in [*manifest["files"], "manifest.json"]:
                data = (source / relative).read_bytes()
                blob = blobs / hashlib.sha256(data).hexdigest()
                blob.write_bytes(data)
                link = root / relative
                link.parent.mkdir(parents=True, exist_ok=True)
                os.symlink(blob, link)
            cached = open_bundle(root)
            task = load_task("pick_cube")
            station = cached.component("stations", task.station).meta
            world = build_world(task, cached, sample_layout(task.layout, station, 0))
            self.assertEqual(world.model.ncam, 4)


@need_bundle
class CalibrationTest(unittest.TestCase):
    def test_calibration_reproduces_the_true_cameras(self):
        from raiden_sim.world.station import (
            WRIST_CALIBRATION_JOINTS,
            compute_calibration,
            raiden_grasp_fk,
        )

        world = world_for("pick_cube")
        calibration = compute_calibration(world)
        model, data = world.model, mujoco.MjData(world.model)
        data.qpos[:] = world.home_qpos
        for side, q in WRIST_CALIBRATION_JOINTS.items():
            data.qpos[world.arms[side].qpos[:6]] = q
        mujoco.mj_kinematics(model, data)
        left_base = pose(data, world.arms["left"].base_body)
        fk = raiden_grasp_fk()
        for name, spec in world.cameras.items():
            entry = calibration["cameras"][name]
            if spec.parent_body is None:
                truth = np.linalg.inv(left_base) @ spec.parent_from_camera
                estimate = rigid(entry["extrinsics"])
            else:
                side = spec.role.split("_")[0]
                base = pose(data, world.arms[side].base_body)
                parent = pose(data, model.body(spec.parent_body).id)
                truth = np.linalg.inv(base) @ parent @ spec.parent_from_camera
                # Exactly what Raiden's converter computes at the calibration pose.
                estimate = fk(WRIST_CALIBRATION_JOINTS[side]) @ rigid(
                    entry["hand_eye_calibration"]
                )
            np.testing.assert_allclose(estimate, truth, atol=1e-9, err_msg=name)
            np.testing.assert_allclose(entry["intrinsics"]["camera_matrix"], spec.K)
        right_from_left = np.asarray(
            calibration["bimanual_transform"]["right_base_to_left_base"]
        )
        right_base = pose(data, world.arms["right"].base_body)
        np.testing.assert_allclose(
            right_from_left, np.linalg.inv(right_base) @ left_base, atol=1e-12
        )

    def test_right_wrist_camera_is_mounted_upside_down_like_the_station(self):
        world = world_for("pick_cube")
        left = world.cameras["left_wrist_camera"].parent_from_camera
        right = world.cameras["right_wrist_camera"].parent_from_camera
        # Image "down" (+Y) points roughly opposite ways on the two wrists.
        self.assertLess(float(left[:3, 1] @ right[:3, 1]), -0.5)


def geom_pose(model, data, g):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = data.geom_xmat[g].reshape(3, 3), data.geom_xpos[g]
    return T


@need_bundle
class StationFixturesTest(unittest.TestCase):
    def test_boards_sit_on_their_locating_pins(self):
        from raiden_sim.world.core import BOARD_PIN_CORRECTION

        task = load_task("pick_cube")
        world = world_for("pick_cube")
        data = mujoco.MjData(world.model)
        mujoco.mj_kinematics(world.model, data)
        station = mujoco.MjModel.from_xml_path(
            str(bundle().component("stations", task.station).mjcf)
        )
        built = mujoco.MjData(station)
        mujoco.mj_kinematics(station, built)
        corrections = BOARD_PIN_CORRECTION[task.station]
        boards = [
            station.geom(g).name
            for g in range(station.ngeom)
            if station.geom(g).name.startswith("board_")
        ]
        self.assertTrue(boards)
        for name in boards:
            offset = next(v for k, v in corrections.items() if name.startswith(k))
            moved = (
                data.geom_xpos[world.model.geom(f"station/{name}").id]
                - built.geom_xpos[station.geom(name).id]
            )
            np.testing.assert_allclose(moved, offset, atol=1e-9, err_msg=name)

    def test_camera_housing_and_desk_mount_follow_the_calibrated_camera(self):
        from raiden_sim.world.station import (
            _camera_mounts,
            _from_rigid,
            _rigid,
            apply_calibration,
            compute_calibration,
        )

        world = world_for("pick_cube")
        model, data = world.model, mujoco.MjData(world.model)
        mujoco.mj_kinematics(model, data)
        mounts = _camera_mounts(model, data, world.cameras)
        kinds = {kind for _, kind in mounts["ego_camera"]}
        self.assertEqual(kinds, {"housing", "mount"})
        before = {g: geom_pose(model, data, g) for g, _ in mounts["ego_camera"]}
        built_camera = world.cameras["ego_camera"].parent_from_camera
        calibration = compute_calibration(world)
        entry = calibration["cameras"]["ego_camera"]["extrinsics"]
        shifted = _from_rigid(entry)
        shifted[:3, 3] += [0.010, 0.0, 0.004]  # 10 mm along the left base's x, 4 mm up
        entry.update(_rigid(shifted))
        world, moved = apply_calibration(world, calibration)
        data = mujoco.MjData(world.model)
        mujoco.mj_kinematics(world.model, data)
        camera = world.cameras["ego_camera"].parent_from_camera
        step = camera[:3, 3] - np.asarray(built_camera)[:3, 3]
        self.assertGreater(np.linalg.norm(step), 0.009)
        for g, kind in mounts["ego_camera"]:
            after = geom_pose(world.model, data, g)
            if kind == "housing":  # rigid with the camera
                np.testing.assert_allclose(
                    np.linalg.inv(camera) @ after,
                    np.linalg.inv(built_camera) @ before[g],
                    atol=1e-9,
                )
            else:  # slides on the table with the camera, upright, at its height
                np.testing.assert_allclose(
                    after[:2, 3] - before[g][:2, 3], step[:2], atol=1e-9
                )
                self.assertAlmostEqual(after[2, 3], before[g][2, 3], places=9)
                np.testing.assert_allclose(after[:3, :3], before[g][:3, :3], atol=1e-9)
        self.assertIn("ego_camera_mount", moved)


@need_bundle
class RollingFrictionTest(unittest.TestCase):
    """gripper rolling_friction: condim 6 and friction[2] on the finger pads and sheets, nothing else."""

    def test_rolling_friction_changes_only_the_finger_contacts(self):
        import dataclasses

        def geoms(extra, name="make_coffee"):
            task = load_task(name)
            base = {k: v for k, v in task.gripper.items() if k != "rolling_friction"}
            task = dataclasses.replace(
                task,
                gripper={
                    **base,
                    "finray_sheet_friction": 1.2,
                    "torsional_friction": 0.02,
                    **extra,
                },
            )
            station = bundle().component("stations", task.station).meta
            layout = sample_layout(
                task.layout,
                station,
                0,
                ic_frames=ic_frames(task, bundle()),
                bundle=bundle(),
            )
            m = build_world(task, bundle(), layout).model
            return [
                (
                    m.geom(g).name,
                    int(m.geom_condim[g]),
                    tuple(np.round(m.geom_friction[g], 6)),
                )
                for g in range(m.ngeom)
            ]

        plain, rolled = geoms({}), geoms({"rolling_friction": 0.01})
        changed = [(a, b) for a, b in zip(plain, rolled) if a != b]
        self.assertTrue(changed, "some finger geoms change")
        self.assertTrue(
            any("friction_sheet" in a[0] for a, _ in changed),
            "the friction sheets change",
        )
        for a, b in changed:
            self.assertEqual(b[1], 6)
            self.assertAlmostEqual(b[2][2], 0.01)
            self.assertEqual(
                a[2][:2], b[2][:2]
            )  # sliding and torsional friction unchanged
            self.assertIn(
                b[0].split("/")[0], ("left", "right")
            )  # only the arms' (finger) geoms

    def test_rolling_friction_is_set_for_make_coffee_only(self):
        self.assertEqual(load_task("make_coffee").gripper.get("rolling_friction"), 0.01)
        for name in list_tasks():
            if name != "make_coffee":
                self.assertNotIn("rolling_friction", load_task(name).gripper, name)


@need_bundle
class ObjectContactTest(unittest.TestCase):
    """physics object_contact: an object's collision geoms take its friction and priority, nothing else changes."""

    def test_object_contact_changes_only_the_teapots_contacts(self):
        import dataclasses

        def geoms(physics):
            task = load_task("place_teabag_in_teapot")
            task = dataclasses.replace(task, physics=physics)
            station = bundle().component("stations", task.station).meta
            layout = sample_layout(
                task.layout,
                station,
                0,
                ic_frames=ic_frames(task, bundle()),
                bundle=bundle(),
            )
            w = build_world(task, bundle(), layout)
            m, root = w.model, w.model.body_rootid[w.objects["teapot"]]
            return [
                (
                    int(m.body_rootid[m.geom_bodyid[g]]) == int(root),
                    bool(m.geom_contype[g] or m.geom_conaffinity[g]),
                    int(m.geom_priority[g]),
                    tuple(np.round(m.geom_friction[g], 6)),
                    tuple(np.round(m.geom_solref[g], 6)),
                )
                for g in range(m.ngeom)
            ]

        task = load_task("place_teabag_in_teapot")
        setting = task.physics["object_contact"]
        plain = geoms({k: v for k, v in task.physics.items() if k != "object_contact"})
        with_contact = geoms(dict(task.physics))
        changed = 0
        for before, after in zip(plain, with_contact, strict=True):
            if before[0] and before[1]:  # the teapot's collision geoms
                self.assertEqual(after[2], setting["priority"])
                self.assertAlmostEqual(after[3][0], setting["friction"])
                self.assertEqual(after[3][1:], before[3][1:])
                np.testing.assert_allclose(after[4], setting["solref"])
                changed += 1
            else:
                self.assertEqual(after, before)
        self.assertGreater(changed, 3)


@need_bundle
class AssetFixesTest(unittest.TestCase):
    """The assets carry the toaster's, coffee maker's, mat's and dust pan's collision fixes themselves."""

    def test_the_objects_carry_their_fixes(self):
        m = world_for("toast_bread").model
        root = m.body_rootid[m.body("toaster").id]
        slots = [
            g
            for g in range(m.ngeom)
            if m.body_rootid[m.geom_bodyid[g]] == root and m.geom_priority[g] == 3
        ]
        self.assertGreater(len(slots), 10)
        self.assertTrue(all(abs(m.geom_friction[g, 0] - 0.2) < 1e-9 for g in slots))
        self.assertAlmostEqual(
            m.geom_friction[m.geom("toaster/lever_handle").id, 0], 0.8
        )
        m = world_for("make_coffee").model
        self.assertAlmostEqual(m.jnt_range[m.joint("keurig/lid").id, 1], 1.5)
        # the pod holder's ring, widened from 23.7 mm to about 24.7 mm
        points = []
        for g in range(m.ngeom):
            if "pod_hole" not in (m.geom(g).name or ""):
                continue
            mesh = m.geom_dataid[g]
            a, k = m.mesh_vertadr[mesh], m.mesh_vertnum[mesh]
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, m.geom_quat[g])
            points.append(
                m.mesh_vert[a : a + k].astype(float) @ R.reshape(3, 3).T + m.geom_pos[g]
            )
        ring = np.concatenate(points)[:, :2]
        radius = float(np.linalg.norm(ring - ring.mean(0), axis=1).min())
        self.assertGreater(radius, 0.0242)
        m = world_for("sweep_beans").model
        self.assertTrue(
            m.geom("mat/floor").contype and m.geom("dustpan/lip_ramp").contype
        )
        self.assertEqual(m.geom("mat/collision_0").contype, 0)


if __name__ == "__main__":
    unittest.main()
