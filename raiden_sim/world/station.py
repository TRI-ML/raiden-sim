"""The simulated station's configuration, in Raiden's own file formats.

Writes ``camera.json``, ``calibration_results.json`` and the calibration
reference into the sim configuration directory, so station code loads them
exactly as on a physical station. Calibration is computed from the world, not
measured: scene cameras get their exact pose in the left arm base frame, and
wrist cameras get a hand-eye transform relative to the grasp site of Raiden's
own kinematic model (i2rt YAM), evaluated at the station's wrist-calibration
joint state, as a real wrist calibration is.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from raiden_sim.world.core import _CV_TO_MJ, World, _scaled_intrinsics

#: Joint state replayed by the station's wrist calibration (Raiden's
#: rig_config/fidex_calibration_poses.json, pose_0).
WRIST_CALIBRATION_JOINTS = {
    "left": [
        -0.6540398260471516,
        1.234264133669031,
        1.285763332570383,
        -1.5802624551766211,
        0.1489662012664983,
        -0.8390554665445951,
    ],
    "right": [
        0.7028686961165782,
        1.1621652552071406,
        1.2724116884107737,
        -1.5104524299992388,
        -0.11577782864118369,
        0.6433585107194624,
    ],
}


def _pose(model, data, body: int) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = data.xmat[body].reshape(3, 3)
    T[:3, 3] = data.xpos[body]
    return T


def _rigid(T: np.ndarray) -> dict[str, Any]:
    return {
        "rotation_matrix": T[:3, :3].tolist(),
        "translation_vector": T[:3, 3].tolist(),
    }


def raiden_grasp_fk():
    """Raiden's own forward kinematics (base -> grasp_site), as the converter uses.

    Without i2rt installed, the same model's kinematics (kinematics/
    raiden_yam_4310_linear.xml: i2rt's YAM arm + linear 4310 gripper as
    raiden._xml_paths combines them, geometry removed; equal to i2rt's FK to
    1e-15) evaluated by MuJoCo.
    """
    try:
        from i2rt.robots.kinematics import Kinematics
        from raiden._xml_paths import get_yam_4310_linear_xml_path
    except ImportError:
        from importlib import resources

        xml = (
            resources.files("raiden_sim") / "kinematics" / "raiden_yam_4310_linear.xml"
        ).read_text()
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        site = model.site("grasp_site").id

        def fk(q6) -> np.ndarray:
            data.qpos[:] = 0.0
            data.qpos[:6] = q6
            mujoco.mj_kinematics(model, data)
            T = np.eye(4)
            T[:3, :3] = data.site_xmat[site].reshape(3, 3)
            T[:3, 3] = data.site_xpos[site]
            return T

        return fk

    kinematics = Kinematics(get_yam_4310_linear_xml_path(), "grasp_site")
    nq = kinematics._configuration.model.nq

    def fk(q6) -> np.ndarray:
        q = np.zeros(nq)
        q[:6] = q6
        return np.asarray(kinematics.fk(q), dtype=float)

    return fk


def _from_rigid(entry: Mapping[str, Any]) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = np.asarray(entry["rotation_matrix"], dtype=float)
    T[:3, 3] = entry["translation_vector"]
    return T


def _set_camera(
    model,
    name: str,
    parent_from_camera: np.ndarray,
    K: np.ndarray,
    width: int,
    height: int,
) -> None:
    """A compiled camera's pose (OpenCV convention, in its parent body) and pinhole, as world._add_camera sets them."""
    cam = model.camera(name).id
    xyzw = Rotation.from_matrix(parent_from_camera[:3, :3] @ _CV_TO_MJ).as_quat()
    model.cam_pos[cam] = parent_from_camera[:3, 3]
    model.cam_quat[cam] = [xyzw[3], *xyzw[:3]]
    pixel = (
        model.cam_sensorsize[cam] / model.cam_resolution[cam]
    )  # length units per pixel
    model.cam_intrinsic[cam] = [
        K[0, 0] * pixel[0],
        K[1, 1] * pixel[1],
        ((width - 1) / 2 - K[0, 2]) * pixel[0],
        ((height - 1) / 2 - K[1, 2]) * pixel[1],
    ]


#: Station geoms bolted to the right arm's base (they move with it).
RIGHT_BASE_FIXTURES = ("board_right",)
#: Per compiled model: the right base and its fixtures as built, so repeated
#: calibrations place them from the station's poses, not the last calibration's.
_BUILT: dict[int, dict[str, Any]] = {}


#: How far above the table a station mesh must rise to carry a world-mounted camera (the table itself does not).
MOUNT_MIN_RISE_M = 0.3


def _camera_mounts(model, data, cameras) -> dict[str, list[tuple[int, str]]]:
    """Each world-mounted camera's station geoms, as built: its housing (the mesh around the camera's position) and its
    desk mount (the other station meshes rising above the table, nearest it). The bundle names them mesh_N, so they
    are told apart by where they stand."""
    at = {
        n: np.asarray(s.parent_from_camera, float)[:3, 3]
        for n, s in cameras.items()
        if s.parent_body is None
    }
    if not at:
        return {}
    top = -np.inf
    tabletop = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "station/tabletop")
    if tabletop >= 0:
        top = float(data.geom_xpos[tabletop][2] + model.geom_size[tabletop][2])
    out: dict[str, list[tuple[int, str]]] = {n: [] for n in at}
    for g in range(model.ngeom):
        body = (
            mujoco.mj_id2name(
                model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[g])
            )
            or ""
        )
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if (
            not body.startswith("station")
            or "board_" in name
            or model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH
        ):
            continue
        mesh = model.geom_dataid[g]
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        points = (
            model.mesh_vert[start : start + count] @ data.geom_xmat[g].reshape(3, 3).T
            + data.geom_xpos[g]
        )
        lo, hi = points.min(0), points.max(0)
        if hi[2] < top + MOUNT_MIN_RISE_M:
            continue
        centre = (lo + hi) / 2
        camera = min(at, key=lambda n: float(np.linalg.norm(centre[:2] - at[n][:2])))
        inside = bool(
            np.all(at[camera] >= lo - 0.01) and np.all(at[camera] <= hi + 0.01)
        )
        out[camera].append((g, "housing" if inside else "mount"))
    return out


def _built_poses(model, data, root: int, cameras=None) -> dict[str, Any]:
    fixtures = {}
    for g in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if any(f in name for f in RIGHT_BASE_FIXTURES):
            world_from_geom = np.eye(4)
            world_from_geom[:3, :3] = data.geom_xmat[g].reshape(3, 3)
            world_from_geom[:3, 3] = data.geom_xpos[g]
            fixtures[g] = (world_from_geom, _pose(model, data, model.geom_bodyid[g]))
    mounts = {}
    for camera, geoms in _camera_mounts(model, data, cameras or {}).items():
        mounts[camera] = []
        for g, kind in geoms:
            world_from_geom = np.eye(4)
            world_from_geom[:3, :3] = data.geom_xmat[g].reshape(3, 3)
            world_from_geom[:3, 3] = data.geom_xpos[g]
            mounts[camera].append(
                (g, kind, world_from_geom, _pose(model, data, model.geom_bodyid[g]))
            )
    built_cameras = {
        n: np.asarray(s.parent_from_camera, float).copy()
        for n, s in (cameras or {}).items()
        if s.parent_body is None
    }
    return {
        "right_base": _pose(model, data, root),
        "fixtures": fixtures,
        "mounts": mounts,
        "cameras": built_cameras,
    }


def apply_calibration(
    world: World,
    calibration: Mapping[str, Any],
    fk=None,
    wrist_chain: Mapping[str, Any] | None = None,
    level: bool | np.ndarray = False,
) -> tuple[World, dict[str, Any]]:
    """Put the station where a real station's calibration says it was.

    The inverse of :func:`compute_calibration`, from a Raiden
    ``calibration_results(_v2).json`` in the left arm base frame (v2 snapshots
    are in i2rt_base_bottom, the frame of Raiden's FK and of the IC banks'
    poses): the right arm moves to the bimanual transform, with the station
    geoms bolted to its base (RIGHT_BASE_FIXTURES), scene cameras to their
    extrinsics (their housings with them, their desk mounts sliding along the
    table), wrist cameras to their hand-eye transforms relative to
    Raiden's grasp site, and each calibrated camera takes its intrinsics,
    scaled to the world's render size. The grasp site sits in the sim wrist
    as ``wrist_chain[side]`` says (parent_from_grasp, 4x4: Raiden's grasp site
    averaged over the hand-eye's fit poses), else as Raiden's FK puts it at
    the capture joint state. Cameras the calibration lacks keep the station's.
    ``world.model`` changes in place (its provenance model_sha256 still names
    the station as built); the returned world carries the matching camera
    specs, with how far each part moved (mm, deg). With ``level``, the right
    base keeps its built height and tilt and takes only x, y and yaw from the
    bimanual transform: both bases stand on the table, while the transform's
    height and tilt carry the base boards' pose noise (-27..+19 mm and up to
    12 deg across the 2026 sessions, which sank the right arm and its board
    into the table). ``level`` may instead be a 4x4 right-base-in-left-base
    pose whose height and tilt are used (e.g. the station's median over its
    sessions: the mount's real tilt without one session's outliers).
    """
    model = world.model
    fk = fk or raiden_grasp_fk()
    data = mujoco.MjData(model)
    moved: dict[str, Any] = {}

    def bases(joints):
        data.qpos[:] = world.home_qpos
        for side, q in joints.items():
            data.qpos[world.arms[side].qpos[:6]] = q[:6]
        mujoco.mj_kinematics(model, data)
        return {
            side: _pose(model, data, idx.base_body) for side, idx in world.arms.items()
        }

    def shift(before, after):
        turn = Rotation.from_matrix(before[:3, :3].T @ after[:3, :3]).magnitude()
        return {
            "mm": round(float(1e3 * np.linalg.norm(after[:3, 3] - before[:3, 3])), 1),
            "deg": round(float(np.degrees(turn)), 2),
        }

    world_from_base = bases({})
    root = world.arms["right"].base_body
    if id(model) not in _BUILT:
        _BUILT[id(model)] = _built_poses(model, data, root, world.cameras)
    built = _BUILT[id(model)]
    bimanual = calibration.get("bimanual_transform")
    if bimanual:
        # Raiden's convention: the matrix maps left-base points into the right base.
        right_from_left = np.asarray(bimanual["right_base_to_left_base"], dtype=float)
        target = world_from_base["left"] @ np.linalg.inv(right_from_left)
        if level is not False:
            reference = (
                built["right_base"]
                if isinstance(level, bool)
                else world_from_base["left"] @ np.asarray(level, dtype=float)
            )

            def yaw(T):
                return np.arctan2(T[1, 0], T[0, 0])

            turn = Rotation.from_euler("z", yaw(target) - yaw(reference)).as_matrix()
            target = np.array(target)
            target[:3, :3] = turn @ reference[:3, :3]
            target[2, 3] = reference[2, 3]
        if model.body_parentid[root] != 0:
            raise ValueError("The right arm's base must hang from the world")
        xyzw = Rotation.from_matrix(target[:3, :3]).as_quat()
        model.body_pos[root] = target[:3, 3]
        model.body_quat[root] = [xyzw[3], *xyzw[:3]]
        moved["right_arm"] = shift(world_from_base["right"], target)
        # The right calibration board is bolted to the right arm's base: it moves with it.
        follow = target @ np.linalg.inv(built["right_base"])
        for g, (world_from_geom, world_from_parent) in built["fixtures"].items():
            local = np.linalg.inv(world_from_parent) @ follow @ world_from_geom
            xyzw = Rotation.from_matrix(local[:3, :3]).as_quat()
            model.geom_pos[g] = local[:3, 3]
            model.geom_quat[g] = [xyzw[3], *xyzw[:3]]
        world_from_base = bases({})
    cameras = dict(world.cameras)
    for name, spec in world.cameras.items():
        entry = calibration.get("cameras", {}).get(name)
        if not entry:
            continue
        intrinsics = entry.get("intrinsics") or {}
        K = spec.K
        if "camera_matrix" in intrinsics:
            K = _scaled_intrinsics(
                intrinsics["camera_matrix"],
                intrinsics["image_size"],
                spec.width,
                spec.height,
            )
        if spec.parent_body is None:
            extrinsics = entry.get("extrinsics") or {}
            if (
                not extrinsics.get("success", True)
                or "rotation_matrix" not in extrinsics
            ):
                continue
            pose = world_from_base["left"] @ _from_rigid(extrinsics)
            # The camera's housing moves with it; its desk mount, clamped to the table, slides with it (left in
            # place, the ego camera's pole can stand in the right base's board after calibration).
            built_camera = built["cameras"].get(name)
            for g, kind, world_from_geom, world_from_parent in built["mounts"].get(
                name, ()
            ):
                if kind == "housing":
                    target = pose @ np.linalg.inv(built_camera) @ world_from_geom
                else:
                    target = world_from_geom.copy()
                    target[:2, 3] += pose[:2, 3] - built_camera[:2, 3]
                local = np.linalg.inv(world_from_parent) @ target
                xyzw = Rotation.from_matrix(local[:3, :3]).as_quat()
                model.geom_pos[g] = local[:3, 3]
                model.geom_quat[g] = [xyzw[3], *xyzw[:3]]
            if built["mounts"].get(name):
                moved[f"{name}_mount"] = {
                    "mm": round(
                        float(1e3 * np.linalg.norm(pose[:2, 3] - built_camera[:2, 3])),
                        1,
                    )
                }
        else:
            hand_eye = entry.get("hand_eye_calibration") or {}
            if not hand_eye.get("success", True) or "rotation_matrix" not in hand_eye:
                continue
            side = spec.role.split("_")[0]
            if wrist_chain and side in wrist_chain:
                # Raiden's grasp site in the sim wrist, averaged over the poses the hand-eye was fitted on.
                parent_from_grasp = np.asarray(wrist_chain[side], dtype=float)
            else:
                q = entry.get("capture_joint_state") or WRIST_CALIBRATION_JOINTS[side]
                at_capture = bases({side: q})
                world_from_parent = _pose(model, data, model.body(spec.parent_body).id)
                parent_from_grasp = (
                    np.linalg.inv(world_from_parent) @ at_capture[side] @ fk(q[:6])
                )
            pose = parent_from_grasp @ _from_rigid(hand_eye)
        _set_camera(model, name, pose, K, spec.width, spec.height)
        moved[name] = shift(spec.parent_from_camera, pose)
        cameras[name] = dataclasses.replace(
            spec, parent_from_camera=pose, K=np.asarray(K, dtype=float)
        )
    return dataclasses.replace(world, cameras=MappingProxyType(cameras)), moved


def compute_calibration(world: World) -> dict[str, Any]:
    model = world.model
    data = mujoco.MjData(model)
    data.qpos[:] = world.home_qpos
    for side, joints in WRIST_CALIBRATION_JOINTS.items():
        data.qpos[world.arms[side].qpos[:6]] = joints
    mujoco.mj_kinematics(model, data)
    world_from_base = {
        side: _pose(model, data, idx.base_body) for side, idx in world.arms.items()
    }
    left_from_world = np.linalg.inv(world_from_base["left"])
    fk = raiden_grasp_fk()
    cameras: dict[str, Any] = {}
    for name, spec in world.cameras.items():
        intrinsics = {
            "camera_matrix": spec.K.tolist(),
            "distortion_coeffs": [0.0] * 5,
            "image_size": [spec.width, spec.height],
            "source": "raiden_sim_render",
        }
        if spec.parent_body is None:
            cameras[name] = {
                "intrinsics": intrinsics,
                "extrinsics": {
                    "success": True,
                    **_rigid(left_from_world @ spec.parent_from_camera),
                    "reference_frame": "left_arm_base",
                },
            }
            continue
        side = spec.role.split("_")[0]
        world_from_camera = (
            _pose(model, data, model.body(spec.parent_body).id)
            @ spec.parent_from_camera
        )
        base_from_camera = np.linalg.inv(world_from_base[side]) @ world_from_camera
        joints = WRIST_CALIBRATION_JOINTS[side]
        ee_from_camera = np.linalg.inv(fk(joints)) @ base_from_camera
        cameras[name] = {
            "type": "wrist_one_shot",
            "method": "raiden_sim_exact_at_known_joint_state",
            "arm": side,
            "intrinsics": intrinsics,
            "capture_joint_state": [*joints, 1.0],
            "hand_eye_calibration": {
                "success": True,
                **_rigid(ee_from_camera),
                "reference_frame": f"{side}_grasp_site",
            },
        }
    right_from_left = np.linalg.inv(world_from_base["right"]) @ world_from_base["left"]
    return {
        "cameras": cameras,
        "bimanual_transform": {
            # Raiden's convention: this matrix maps left-base points into the
            # right base (see raiden.calibration.base_frame), despite the key's name.
            "right_base_to_left_base": right_from_left.tolist(),
            "method": "raiden_sim_exact",
            "translation_m_right_base_in_left_base": (
                left_from_world @ world_from_base["right"]
            )[:3, 3].tolist(),
        },
        "source": "raiden_sim (computed from the simulated station, not measured)",
    }


def camera_config(world: World, fps: float) -> dict[str, Any]:
    return {
        name: {
            "serial": f"sim:{name}",
            "type": "sim",
            "role": spec.role,
            "fps": int(round(fps)),
        }
        for name, spec in world.cameras.items()
    }


def write_station_config(config_dir: Path, world: World, fps: float) -> dict[str, Path]:
    """(Re)write the sim station's camera config, calibration and reference."""
    from raiden.calibration.base_frame import stamp

    config_dir.mkdir(parents=True, exist_ok=True)
    # The poses are in the sim's base bodies' frame, Raiden's runtime one; an
    # unlabelled file is read as the older calibration-model frame and every
    # static camera raised 10 mm (raiden.calibration.base_frame.to_runtime).
    calibration = stamp(compute_calibration(world))
    paths = {
        "camera": config_dir / "camera.json",
        "calibration": config_dir / "calibration_results.json",
        "reference": config_dir / "rig_config" / "calibration_reference.json",
    }
    paths["reference"].parent.mkdir(exist_ok=True)
    paths["camera"].write_text(json.dumps(camera_config(world, fps), indent=2) + "\n")
    for key in ("calibration", "reference"):
        paths[key].write_text(json.dumps(calibration, indent=2) + "\n")
    return paths
