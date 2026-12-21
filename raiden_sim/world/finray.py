"""Fin Ray fingers drawn closing round what they hold (Blender rendering only).

The stations' printed TPU fingers wrap the part they squeeze: their faces close
round a utensil handle and onto each other. The simulated fingers are rigid and
stop one part-width apart, which the wrist cameras would show as a gap. With
the gripper setting ``finray_visual: true`` the Blender renderer draws, for
every state:

* each gripper's carriages where the station's reading would put them:
  ``max(closed, carriage - squeeze / finray_visual_k)``, with the squeeze per
  finger in N (``FinrayVisual.squeeze``, set by the caller from the actuator
  force; else the gripper's ``squeeze_n`` whenever both faces touch something);
* each finger and its grip pad as a mesh whose contact face gives way where the
  extra closure would take it into what it holds: rays from the rigid face
  along its normal find the free space in front of it (geoms and flexes, not the
  robot), and the face is pushed back by what that space leaves no room for,
  the dent spread over ``finray_visual_spread_mm`` along the face and fading
  toward the back beam. ``finray_visual_rigid_width`` gives each row along the
  finger its widest push across the width, as the ribs do.

Physics, contacts and readings are unchanged; only the drawn meshes move.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import mujoco
import numpy as np

KEYS = (
    "finray_visual",
    "finray_visual_k",
    "finray_visual_spread_mm",
    "finray_visual_rigid_width",
)
SIDES = ("left", "right")
SPREAD_C = 0.0005  # m: how far a dent spreads across the face (the TPU face is soft)
BACK = 0.35  # the share of the face's dent the back beam takes
EDGE = 0.0015  # m: the finger meshes are subdivided to edges this long
# m: how far the drawn surface stays clear of what it holds (the visual meshes
# sit ~0.2-0.3 mm proud of the collision hulls)
MARGIN = 0.0003
NA, NC = (
    44,
    32,
)  # ray grid on each contact face: along the finger, across it (~1.6 mm cells: a 13 mm shaft spans ~8 columns)
RAY_BACK = 0.001  # rays start this far behind the physical face
RAY_HOPS = 32  # a dent ray passes through at most this many of the robot's own geoms before it gives up


def _ray_past_robot(model, data, origin, direction, exclude_body, robot_bodies, hit):
    """Distance along ``direction`` to the first geom that is not the robot's (-1: none). The rays start behind the
    physical face, inside the finger's own visual meshes (the Fin Ray mesh, the grip pad, the friction sheets): a ray
    that stopped at those would see free space and leave the face undented, so it is re-cast past every robot hit."""
    p = np.array(origin, float)
    total = 0.0
    for _ in range(RAY_HOPS):
        d = mujoco.mj_ray(model, data, p, direction, None, 1, exclude_body, hit)
        if d < 0:
            return -1.0
        if int(model.geom_bodyid[hit[0]]) not in robot_bodies:
            return total + d
        step = d + 1e-6
        total += step
        p = p + step * np.asarray(direction, float)
    return -1.0


def _subdivide(vertices, faces, max_edge):
    import trimesh

    v, f = trimesh.remesh.subdivide_to_size(
        vertices, faces, max_edge=max_edge, max_iter=12
    )
    return np.asarray(v, float), np.asarray(f, np.int32)


def _clamp(model, ref, b, to_pad, mid, u, normal, depth_max):
    """How far along the finger (face coordinate a) the adapter clamps it: next to the face, and anywhere (the back
    beam). The bolted root does not move."""
    carriage = int(model.body_parentid[model.body_parentid[b]])
    held = []
    for g in np.flatnonzero(
        (model.geom_bodyid == carriage)
        & (model.geom_type == mujoco.mjtGeom.mjGEOM_MESH)
    ):
        if "adapter" not in model.geom(g).name or not (
            model.geom_contype[g] or model.geom_conaffinity[g]
        ):
            continue
        mesh = model.geom_dataid[g]
        s0, n0 = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        held.append(
            to_pad(
                model.mesh_vert[s0 : s0 + n0] @ ref.geom_xmat[g].reshape(3, 3).T
                + ref.geom_xpos[g]
            )
        )
    if not held:
        return -np.inf, -np.inf
    held = np.concatenate(held)
    ha, he = (held - mid) @ u, (mid - held) @ normal
    inside = (he > -0.002) & (he < depth_max + 0.002)
    return float(ha[inside & (he < 0.004)].max()), float(ha[inside].max())


CLAMP_RAMP = 0.003  # m past the clamp's edge over which the bend fades in


def _subtree(model, root):
    out = set()
    for b in range(model.nbody):
        x = b
        while x > 0 and x != root:
            x = int(model.body_parentid[x])
        if x == root:
            out.add(b)
    return out


@dataclass
class _Geom:
    geom: int
    rest: np.ndarray  # V x 3, geom frame (subdivided)
    faces: np.ndarray
    a: np.ndarray  # face coordinates of each vertex: along the finger, across it
    c: np.ndarray
    weight: (
        np.ndarray
    )  # how much of the face's dent the vertex takes (1 on the face, BACK at the back)
    to_geom: np.ndarray  # 3 x 3: pad frame -> geom frame
    normal_geom: (
        np.ndarray
    )  # the face normal (toward the other finger) in the geom frame
    disp: np.ndarray = field(default=None)  # this state's displacement, geom frame
    e: np.ndarray = field(
        default=None
    )  # depth of each vertex behind the contact face (m; < 0: proud of it)


@dataclass
class _Pad:
    body: int
    normal: np.ndarray  # pad frame, toward the other finger
    origins: np.ndarray  # (NA*NC) x 3 ray origins on the face, pad frame
    a_grid: np.ndarray
    c_grid: np.ndarray
    along_normal: float  # face travel along its normal per metre of closing
    geoms: list
    free: np.ndarray = field(default=None)


@dataclass
class _Arm:
    side: str
    q_left: int  # qpos addresses of the two finger slides
    q_right: int
    closed: float
    robot_bodies: set
    pads: list


class FinrayVisual:
    def __init__(self, model: mujoco.MjModel, world, gripper: Mapping[str, Any]):
        self.model = model
        self.k = float(gripper.get("finray_visual_k", 5000.0))
        self.spread = (
            float(gripper.get("finray_visual_spread_mm", 3.0)) / 1e3
        )  # along the finger
        # Fin Ray ribs run across the finger: a face cannot close on one side of its width while the part holds the other
        # side open, so each row along the finger takes its widest push across the width
        self.rigid_width = str(
            gripper.get("finray_visual_rigid_width", "false")
        ).lower() in ("1", "true", "yes")
        self.spread_c = SPREAD_C
        self.back = BACK
        self.default_squeeze = float(gripper.get("squeeze_n", 50.0))
        edge = EDGE
        self.margin = MARGIN
        self.squeeze: dict[str, float] | None = (
            None  # per finger, N; None: inferred from the faces' contact
        )
        self._saved = None
        meta = getattr(world, "robot", None) or {}
        pad_names = list(meta.get("finger_pad_bodies", ("lf_down", "rf_down")))
        ref = mujoco.MjData(model)
        ref.qpos[:] = world.home_qpos
        mujoco.mj_kinematics(model, ref)
        self.arms: list[_Arm] = []
        self.geoms: dict[int, _Geom] = {}
        for side in SIDES:
            if side not in world.arms:
                continue
            idx = world.arms[side]
            jl, jr = (
                model.joint(f"{side}/left_finger").id,
                model.joint(f"{side}/right_finger").id,
            )
            arm_root = int(model.body_rootid[model.jnt_bodyid[jl]])
            # the closing direction of each pad: open both fingers a millimetre and see where the pads go
            open_ = mujoco.MjData(model)
            open_.qpos[:] = ref.qpos
            open_.qpos[model.jnt_qposadr[jl]] += 1e-3
            open_.qpos[model.jnt_qposadr[jr]] -= 1e-3
            mujoco.mj_kinematics(model, open_)
            wrist = ref.xpos[model.body(f"{side}/link_6").id]
            grasp = ref.site_xpos[model.site(f"{side}/grasp_site").id]
            pads = []
            for pad_name in pad_names:
                b = model.body(f"{side}/{pad_name}").id
                pads.append(self._pad(model, ref, open_, b, wrist, grasp, edge))
            self.arms.append(
                _Arm(
                    side,
                    int(model.jnt_qposadr[jl]),
                    int(model.jnt_qposadr[jr]),
                    float(idx.finger_closed),
                    _subtree(model, arm_root),
                    pads,
                )
            )
        self.geom_ids = sorted(self.geoms)

    # -- set-up ---------------------------------------------------------------------------------
    def _pad(self, model, ref, open_, b, wrist, grasp, edge) -> _Pad:
        from scipy.spatial import ConvexHull

        R, x = ref.xmat[b].reshape(3, 3), ref.xpos[b]
        to_pad = lambda p: (np.asarray(p) - x) @ R  # noqa: E731
        points = []
        for g in np.flatnonzero(
            (model.geom_bodyid == b) & (model.geom_type == mujoco.mjtGeom.mjGEOM_MESH)
        ):
            if not (model.geom_contype[g] or model.geom_conaffinity[g]):
                continue
            mesh = model.geom_dataid[g]
            s, n = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
            points.append(
                to_pad(
                    model.mesh_vert[s : s + n] @ ref.geom_xmat[g].reshape(3, 3).T
                    + ref.geom_xpos[g]
                )
            )
        points = np.concatenate(points)
        w, s = to_pad(wrist), to_pad(grasp)
        long = (s - w) / np.linalg.norm(s - w)
        centre = points.mean(0)
        inward = (w + (centre - w).dot(long) * long) - centre
        inward -= inward.dot(long) * long
        inward /= np.linalg.norm(inward)
        hull = ConvexHull(
            points
        )  # the contact face: the largest near-coplanar hull facets facing the other finger
        normals = hull.equations[:, :3]
        tri = points[hull.simplices]
        areas = 0.5 * np.linalg.norm(
            np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
        )
        facing = np.flatnonzero(normals @ inward > 0.5)
        best, best_area = None, 0.0
        for i in facing:
            group = facing[normals[facing] @ normals[i] > np.cos(np.radians(5))]
            if areas[group].sum() > best_area:
                best, best_area = group, areas[group].sum()
        normal = (areas[best, None] * normals[best]).sum(0)
        normal /= np.linalg.norm(normal)
        face = points[np.unique(hull.simplices[best])]
        mid = face.mean(0)
        u = long - long.dot(normal) * normal
        u /= np.linalg.norm(u)
        v = np.cross(normal, u)
        fa, fc = (face - mid) @ u, (face - mid) @ v
        clamp_f, clamp_b = _clamp(
            model,
            ref,
            b,
            to_pad,
            mid,
            u,
            normal,
            float(((mid - points) @ normal).max()),
        )
        a_grid = np.linspace(fa.min() + 5e-4, fa.max() - 5e-4, NA)
        c_grid = np.linspace(fc.min() + 5e-4, fc.max() - 5e-4, NC)
        A, C = np.meshgrid(a_grid, c_grid, indexing="ij")
        origins = mid + A.reshape(-1, 1) * u + C.reshape(-1, 1) * v
        closing = -(open_.xpos[b] - x) / 1e-3  # world, per metre of closing
        along_normal = float((closing @ R) @ normal)
        geoms = []
        parent_ok = {
            b,
            int(model.body_parentid[b]),
            int(model.body_parentid[model.body_parentid[b]]),
        }
        for g in range(model.ngeom):
            name = model.geom(g).name
            if (
                model.geom_contype[g]
                or model.geom_conaffinity[g]
                or model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH
            ):
                continue
            if int(model.geom_bodyid[g]) not in parent_ok:
                continue
            if not (
                ("finray_mated" in name and "adapter" not in name)
                or name.endswith("_grip_pad")
            ):
                continue
            Rg, xg = ref.geom_xmat[g].reshape(3, 3), ref.geom_xpos[g]
            # the finger mesh must lie on this pad (both carriages share a parent at link_6)
            mesh = model.geom_dataid[g]
            s0, n0 = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
            raw = model.mesh_vert[s0 : s0 + n0].astype(float)
            world_pts = raw @ Rg.T + xg
            if np.linalg.norm(to_pad(world_pts).mean(0) - centre) > 0.03:
                continue
            f0, fn = model.mesh_faceadr[mesh], model.mesh_facenum[mesh]
            rest, faces = _subdivide(raw, model.mesh_face[f0 : f0 + fn], edge)
            p = to_pad(rest @ Rg.T + xg)
            a, c, e = (p - mid) @ u, (p - mid) @ v, (mid - p) @ normal
            # depth of the finger behind the face at each point along it (Fin Ray: deep at the root, 0 at the tip)
            pa = (points - mid) @ u
            depth = (mid - points) @ normal
            bins = np.linspace(pa.min(), pa.max(), 16)
            centres = 0.5 * (bins[1:] + bins[:-1])
            deepest = np.array(
                [
                    depth[(pa >= lo) & (pa <= hi)].max(initial=1e-3)
                    for lo, hi in zip(bins[:-1], bins[1:])
                ]
            )
            e_max = np.maximum(np.interp(a, centres, deepest), 1e-3)
            weight = self.back + (1 - self.back) * np.clip(
                1 - np.maximum(e, 0) / e_max, 0, 1
            )
            # the bolted root does not bend: nothing inside the adapter's clamp, fading in past its edge
            near_back = np.clip(np.maximum(e, 0) / e_max, 0, 1) > 0.5
            clamp_edge = np.where(near_back, clamp_b, clamp_f)
            weight = weight * np.clip((a - clamp_edge) / CLAMP_RAMP, 0.0, 1.0)
            to_geom = Rg.T @ R  # pad frame -> geom frame
            self.geoms[g] = _Geom(
                g, rest, faces, a, c, weight, to_geom, to_geom @ normal, e=e
            )
            geoms.append(self.geoms[g])
        return _Pad(b, normal, origins, a_grid, c_grid, along_normal, geoms)

    # -- per state ------------------------------------------------------------------------------
    def prepare(self, data: mujoco.MjData) -> None:
        """Rays on the physical state, then the fingers moved to the reading's closure (``restore`` undoes it)."""
        from scipy.ndimage import gaussian_filter, grey_dilation

        m = self.model
        self._saved = []
        hit = np.zeros(1, np.int32)
        moved = False
        for arm in self.arms:
            for pad in arm.pads:
                R, x = data.xmat[pad.body].reshape(3, 3), data.xpos[pad.body]
                n_world = R @ pad.normal
                origins = x + (pad.origins - RAY_BACK * pad.normal) @ R.T
                free = np.full(len(origins), np.inf)
                for i, o in enumerate(origins):
                    # every geom group: the held part's visual mesh as well as its collision geoms (the nearer wins)
                    d = _ray_past_robot(
                        m, data, o, n_world, pad.body, arm.robot_bodies, hit
                    )
                    if d >= 0:
                        free[i] = d - RAY_BACK - self.margin
                    for f in range(m.nflex):
                        d = mujoco.mj_rayFlex(
                            m,
                            data,
                            0,
                            False,
                            False,
                            True,
                            False,
                            f,
                            o,
                            n_world,
                            None,
                            None,
                        )
                        if d >= 0:
                            free[i] = min(
                                free[i],
                                d - RAY_BACK - float(m.flex_radius[f]) - self.margin,
                            )
                pad.free = free
            if self.squeeze is not None:
                squeeze = float(self.squeeze.get(arm.side, 0.0))
            else:  # both faces touching something: the gripper is squeezing it
                squeeze = (
                    self.default_squeeze
                    if all(p.free.min() < 1e-3 for p in arm.pads)
                    else 0.0
                )
            q = float(data.qpos[arm.q_left])
            q_vis = max(arm.closed, q - squeeze / self.k)
            delta = q - q_vis
            for pad in arm.pads:
                travel = delta * pad.along_normal
                push = (
                    np.clip(travel - pad.free, 0.0, travel + 1e-3).reshape(NA, NC)
                    if travel > 0
                    else np.zeros((NA, NC))
                )
                if self.rigid_width:
                    push = np.repeat(push.max(axis=1, keepdims=True), NC, axis=1)
                raw = push.copy()
                if push.any():
                    cell, cell_c = (
                        pad.a_grid[1] - pad.a_grid[0],
                        max(pad.c_grid[1] - pad.c_grid[0], 1e-4),
                    )
                    r = max(1, int(round(0.5 * self.spread / cell)))
                    rc = int(round(0.5 * self.spread_c / cell_c))
                    push = grey_dilation(push, size=(2 * r + 1, 2 * rc + 1))
                    push = gaussian_filter(
                        push,
                        sigma=(self.spread / cell, self.spread_c / cell_c),
                        mode="nearest",
                    )
                    # never less than what the rays need: the smoothing must not let the drawn face back into the part.
                    # The raw push is taken over each ray's neighbours (one cell), so the bilinear interpolation between
                    # rays (a curved part between two rows / columns) cannot fall short of it either.
                    push = np.maximum(push, grey_dilation(raw, size=(3, 3)))
                for gm in pad.geoms:
                    if not push.any():
                        gm.disp = None
                        continue
                    ia = np.clip(
                        (gm.a - pad.a_grid[0]) / (pad.a_grid[1] - pad.a_grid[0]),
                        0,
                        NA - 1.001,
                    )
                    ic = np.clip(
                        (gm.c - pad.c_grid[0]) / (pad.c_grid[1] - pad.c_grid[0]),
                        0,
                        NC - 1.001,
                    )
                    i0, j0 = ia.astype(int), ic.astype(int)
                    fa, fc = ia - i0, ic - j0
                    val = (
                        push[i0, j0] * (1 - fa) * (1 - fc)
                        + push[i0 + 1, j0] * fa * (1 - fc)
                        + push[i0, j0 + 1] * (1 - fa) * fc
                        + push[i0 + 1, j0 + 1] * fa * fc
                    )
                    dent = val * gm.weight
                    if gm.e is not None:
                        # where the face gives way, no vertex may stay in the part: one e behind the face needs val - e
                        # (the back fade only for what lies deeper than the dent; the drawn surface proud of the
                        # physical face, e < 0, goes back by that much more)
                        dent = np.where(val > 0, np.maximum(dent, val - gm.e), dent)
                    gm.disp = -dent[:, None] * gm.normal_geom[None, :]
            if delta > 0:
                self._saved.append(
                    (arm.q_left, q, arm.q_right, float(data.qpos[arm.q_right]))
                )
                data.qpos[arm.q_left] = q_vis
                data.qpos[arm.q_right] = float(data.qpos[arm.q_right]) + delta
                moved = True
        if moved:
            mujoco.mj_kinematics(m, data)

    def restore(self, data: mujoco.MjData) -> None:
        if not self._saved:
            return
        for ql, vl, qr, vr in self._saved:
            data.qpos[ql], data.qpos[qr] = vl, vr
        self._saved = None
        mujoco.mj_kinematics(self.model, data)

    def vertices(self, data: mujoco.MjData, geom: int) -> np.ndarray:
        gm = self.geoms[geom]
        local = gm.rest if gm.disp is None else gm.rest + gm.disp
        return local @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
