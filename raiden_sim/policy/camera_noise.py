"""Deterministic physical camera perturbations with nominal reported calibration."""

import zlib

import numpy as np


def sample_ego_bump(task, seed, t_mm, r_deg, distribution="gauss"):
    """Return RNG seed, left-base translation (m), camera axis and angle (degrees).

    ``t_mm`` is either a per-axis Gaussian standard deviation or an exact
    radius. Both modes consume the same draws, preserving direction and rotation.
    """
    if distribution not in ("gauss", "fixed-radius"):
        raise ValueError(f"Unknown ego-bump distribution: {distribution}")
    if not np.isfinite([t_mm, r_deg]).all() or min(t_mm, r_deg) < 0:
        raise ValueError("Camera-noise magnitudes must be finite and nonnegative")
    rng_seed = zlib.crc32(f"{task}:{seed}".encode())
    rng = np.random.default_rng(rng_seed)
    translation, axis = rng.normal(size=3), rng.normal(size=3)
    axis = axis / np.linalg.norm(axis)
    # Consume exactly the original draws, including the angle, in both modes.
    angle = float(rng.normal() * r_deg)
    if distribution == "fixed-radius":
        translation = translation / np.linalg.norm(translation)
    translation = translation * t_mm / 1000.0
    return rng_seed, translation, axis, angle


def apply_ego_bump(
    world, task, seed, spec, name="ego_camera", recalibrate=False, distribution="gauss"
):
    """Move the rendered ego camera; keep its reported OpenCV calibration nominal.

    ``spec`` is ``translation_mm,rotation_std_deg``. Translation is in the
    left-base frame; rotation is about a sampled camera-frame axis. The returned
    world's camera visibility excludes nearby mount geometry only in ego views.
    The model's camera pose changes in place; physics geometry does not change.
    Call after applying an IC's nominal calibration. ``recalibrate`` is for
    separately labelled controls, not the camera-noise experiment.
    """
    import dataclasses
    from types import MappingProxyType

    import mujoco
    from scipy.spatial.transform import Rotation

    from raiden_sim.world.station import _set_camera

    t_mm, r_deg = (float(x) for x in spec.split(","))
    rng_seed, t_vec, axis, angle = sample_ego_bump(
        task, seed, t_mm, r_deg, distribution
    )
    Rn = Rotation.from_rotvec(axis * np.radians(angle)).as_matrix()
    m = world.model
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)

    def T_body(bid):
        T = np.eye(4)
        T[:3, :3] = d.xmat[bid].reshape(3, 3)
        T[:3, 3] = d.xpos[bid]
        return T

    cam = world.cameras[name]
    P = np.eye(4) if cam.parent_body is None else T_body(m.body(cam.parent_body).id)
    L = T_body(world.arms["left"].base_body)
    T_left_cam = np.linalg.inv(L) @ P @ np.asarray(cam.parent_from_camera, float)
    moved = T_left_cam.copy()
    moved[:3, :3] = T_left_cam[:3, :3] @ Rn
    moved[:3, 3] = T_left_cam[:3, 3] + t_vec
    parent_from_moved = np.linalg.inv(P) @ L @ moved
    _set_camera(
        m, name, parent_from_moved, np.asarray(cam.K, float), cam.width, cam.height
    )
    # The station mesh stays in place. Exclude small nearby mount parts from
    # this camera if the nominal view does not see them, or the moved camera
    # intersects their vicinity. Keep global geometry groups, wrist visibility
    # and physics unchanged. Large station bodies are never excluded here.
    MOUNT_M = 0.05
    c_nom = (L @ T_left_cam)[:3, 3]
    c_mov = (L @ moved)[:3, 3]

    def box_dist(g, p):
        c = d.geom_xpos[g] + d.geom_xmat[g].reshape(3, 3) @ m.geom_aabb[g][:3]
        q = d.geom_xmat[g].reshape(3, 3).T @ (p - c)
        return float(np.linalg.norm(np.maximum(np.abs(q) - m.geom_aabb[g][3:], 0.0)))

    # A 32 x 24 OpenCV ray grid identifies parts visible from the nominal pose.
    # Those remain visible unless the moved camera comes within MOUNT_M of them.
    Rw, K = (L @ T_left_cam)[:3, :3], np.asarray(cam.K, float)
    seen, gid = set(), np.zeros(1, np.int32)
    for v in np.linspace(0.01, 0.99, 24):
        for u in np.linspace(0.01, 0.99, 32):
            ray = Rw @ np.array(
                [
                    (u * cam.width - K[0, 2]) / K[0, 0],
                    (v * cam.height - K[1, 2]) / K[1, 1],
                    1.0,
                ]
            )
            if (
                mujoco.mj_ray(m, d, c_nom, ray / np.linalg.norm(ray), None, 1, -1, gid)
                >= 0
            ):
                seen.add(int(gid[0]))
    hidden = []
    for g in range(m.ngeom):
        gname = m.geom(g).name or ""
        if (
            not gname.startswith("station/")
            or gname in cam.hide_geoms
            or max(m.geom_aabb[g][3:]) > 0.5
        ):
            continue
        near_mov = box_dist(g, c_mov) < MOUNT_M
        if near_mov or (g not in seen and box_dist(g, c_nom) < MOUNT_M):
            hidden.append(gname)
    spec_out = dataclasses.replace(
        cam,
        parent_from_camera=parent_from_moved if recalibrate else cam.parent_from_camera,
        hide_geoms=tuple(cam.hide_geoms) + tuple(hidden),
    )
    world = dataclasses.replace(
        world, cameras=MappingProxyType({**world.cameras, name: spec_out})
    )
    return world, {
        "camera": name,
        "dist": distribution,
        "t_mm": t_mm,
        "r_deg": r_deg,
        "translation_parameter": "radius_mm"
        if distribution == "fixed-radius"
        else "std_mm_per_axis",
        "rotation_distribution": "gauss",
        "translation_norm_mm": float(np.linalg.norm(t_vec) * 1000),
        "t_vec_mm": np.round(t_vec * 1e3, 2).tolist(),
        "angle_deg": round(angle, 3),
        "r_axis_camera": axis.tolist(),
        "recalibrated": bool(recalibrate),
        "mount_hidden": hidden,
        "rng_seed": rng_seed,
        "translation_left_base_m": t_vec.tolist(),
        "signed_angle_deg": angle,
        "nominal_left_from_camera": T_left_cam.tolist(),
        "rendered_left_from_camera": moved.tolist(),
        "reported_left_from_camera": (moved if recalibrate else T_left_cam).tolist(),
        "note": "renders from the moved pose; the clients' calibration (world.cameras) "
        + ("updated to it" if recalibrate else "unchanged"),
    }
