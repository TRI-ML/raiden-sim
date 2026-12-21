"""Assemble one bimanual YAM world from a task spec and the asset bundle.

``build_world`` attaches the station, two copies of the robot and the task's
objects to an MjSpec, adds the calibrated cameras as MuJoCo cameras, and
compiles. Live state belongs to :mod:`raiden_sim.physics`.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from raiden_sim.assets import AssetBundle
from raiden_sim.render.gltf import VISIBLE_GROUPS
from raiden_sim.taskspec import TaskSpec
from raiden_sim.world import objects as parts_
from raiden_sim.world.layout import Pose

SIDES = ("left", "right")
#: Filament renderer settings (lux and EV): a bright, diffusely lit lab like
#: the stations' (the defaults, 80 000 lux shared by the scene lights and a
#: 5 000 lux environment, render the scene dark and contrasty).
FILAMENT = {
    "filament.fallback.scene_light_intensity": 60_000,
    "filament.fallback.environment_light_intensity": 30_000,
}
_ARM_JOINTS = tuple(f"joint{i}" for i in range(1, 7))
# OpenCV camera axes (+Z forward, +Y down) to MuJoCo's (-Z forward, +Y up).
_CV_TO_MJ = np.diag([1.0, -1.0, -1.0])


@dataclass(frozen=True)
class ArmIndices:
    """Model addresses for one arm, resolved by name after compilation."""

    joints: np.ndarray  # joint1..6, left_finger, right_finger
    qpos: np.ndarray
    dofs: np.ndarray
    actuators: np.ndarray  # joint1..6, gripper
    finger_closed: float
    finger_open: float
    base_body: int

    @property
    def finger_travel(self) -> float:
        return self.finger_open - self.finger_closed


@dataclass(frozen=True)
class CameraSpec:
    """A calibrated camera: the station-facing description and its MuJoCo camera."""

    name: str
    role: str  # "scene", "left_wrist" or "right_wrist"
    parent_body: str | None  # model body name; None for world-fixed cameras
    parent_from_camera: np.ndarray  # 4x4, OpenCV convention
    K: np.ndarray  # 3x3 at (width, height)
    width: int
    height: int
    hide_geoms: tuple[str, ...]


@dataclass(frozen=True)
class World:
    model: mujoco.MjModel
    task: TaskSpec
    arms: Mapping[str, ArmIndices]
    objects: Mapping[str, int]  # instance name -> body id
    cameras: Mapping[str, CameraSpec]
    station: Mapping[str, Any]
    robot: Mapping[str, Any]
    home_qpos: np.ndarray  # arms at zero, fingers open, objects at the layout
    provenance: Mapping[str, Any]
    parts: Mapping[str, Any] = field(default_factory=dict)  # name -> objects.Parts
    materials: Mapping[str, Any] = field(default_factory=dict)  # name -> Material
    fields: Mapping[str, Any] = field(default_factory=dict)  # name -> field geometry
    home_mocap: Mapping[str, tuple] = field(default_factory=dict)  # name -> (pos, wxyz)


def _absolutize(spec: mujoco.MjSpec, path: Path) -> mujoco.MjSpec:
    """Make mesh and texture paths absolute without following symlinks.

    The Hugging Face cache links each file to an extension-less blob. MuJoCo
    picks the loader from the extension and names unnamed meshes after the
    file, so the link's own name must be kept.
    """
    for mesh in spec.meshes:
        if mesh.file:
            mesh.file = os.path.abspath(path.parent / spec.meshdir / mesh.file)
    for texture in spec.textures:
        if texture.file:
            texture.file = os.path.abspath(path.parent / spec.texturedir / texture.file)
    return spec


def _wxyz(quat_xyzw) -> list[float]:
    x, y, z, w = quat_xyzw
    return [w, x, y, z]


def _scaled_intrinsics(K, resolution, width, height) -> np.ndarray:
    """Keep the horizontal field of view and square pixels at another size."""
    K = np.array(K, dtype=float)
    scale = width / resolution[0]
    K[:2] *= scale
    K[1, 2] += (height - resolution[1] * scale) / 2
    return K


def _add_camera(
    body,
    name: str,
    parent_from_camera: np.ndarray,
    K: np.ndarray,
    width: int,
    height: int,
):
    """Add a fixed MuJoCo camera that renders exactly the OpenCV pinhole ``K``.

    MuJoCo 4's principal-point offset is measured from the image centre with
    both axes reversed relative to OpenCV (3.3.5 reversed only x); with pixel
    centres at integer coordinates this reproduces the OpenCV projection to
    about 0.1 px (tests/test_world.py).
    """
    rotation = parent_from_camera[:3, :3] @ _CV_TO_MJ
    quat = Rotation.from_matrix(rotation).as_quat()
    camera = body.add_camera(name=name, pos=parent_from_camera[:3, 3], quat=_wxyz(quat))
    camera.mode = mujoco.mjtCamLight.mjCAMLIGHT_FIXED
    camera.resolution = (width, height)
    camera.sensor_size = (width * 1e-3, height * 1e-3)  # nominal 1 um pixels
    camera.focal_pixel = (float(K[0, 0]), float(K[1, 1]))
    camera.principal_pixel = (
        (width - 1) / 2 - float(K[0, 2]),
        (height - 1) / 2 - float(K[1, 2]),
    )
    return camera


def _apply_render(arm: mujoco.MjSpec, robot_component) -> None:
    """Swap visual geoms for the robot's render meshes and station palette.

    Only visual (non-colliding, massless) geoms change, so dynamics and
    contacts are exactly the source MJCF's. Each geom keeps its name, or gets
    ``<name>_<i>`` when one mesh becomes several (shell and housing).
    """
    render = robot_component.meta.get("render")
    if not render:
        return
    for name, entry in render["materials"].items():
        material = arm.material(name) or arm.add_material(name=name)
        material.rgba = entry["rgba"]
    for geom_name, parts in render["geoms"].items():
        geom = arm.geom(geom_name)
        if geom is None:
            continue  # e.g. the other side's wrist camera, already removed
        if geom.contype or geom.conaffinity:
            raise ValueError(
                f"{geom_name}: render meshes may only replace visual geoms"
            )
        body, pos, quat, group = (
            geom.parent,
            list(geom.pos),
            list(geom.quat),
            geom.group,
        )
        arm.delete(geom)
        for index, part in enumerate(parts):
            mesh_name = "render/" + Path(part["mesh"]).stem
            if arm.mesh(mesh_name) is None:
                arm.add_mesh(
                    name=mesh_name,
                    file=os.path.abspath(robot_component.root / part["mesh"]),
                )
            body.add_geom(
                name=geom_name if len(parts) == 1 else f"{geom_name}_{index}",
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname=mesh_name,
                material=part["material"],
                pos=pos,
                quat=quat,
                group=group,
                contype=0,
                conaffinity=0,
                mass=0,
                density=0,
            )


#: The friction sheet: thickness (m), how far it stands proud of the TPU face,
#: and how far short of the fingertip's edge it stops.
SHEET_THICKNESS, SHEET_PROUD, SHEET_TIP = 0.001, 0.0003, 0.003


def _set_solimp(geom, value) -> None:
    """The gripper's ``solimp`` on a finger contact geom (the friction sheets copy the TPU hull's).

    A number sets dmin = dmax: the contact is as hard at first touch as when pressed. A list
    [dmin, dmax, width(, midpoint, power)] sets MuJoCo's impedance curve, e.g. [0.6, 0.99, 0.0005]: soft at first
    touch, full stiffness 0.5 mm in, so a fast finger closing on a thin, light utensil does not kick it away in one
    step. Contacts with a higher-priority partner (a flex, priority 2) take the partner's solimp instead.
    """
    if isinstance(value, (list, tuple)):
        v = [float(x) for x in value]
        if not 2 <= len(v) <= 5:
            raise ValueError(
                f"gripper solimp needs 2 to 5 values [dmin, dmax, width, midpoint, power], got {value!r}"
            )
        geom.solimp[: len(v)] = v
    else:
        geom.solimp[:2] = float(value)


def _finray_sheets(arm: mujoco.MjSpec, meta, gripper: Mapping[str, Any]) -> None:
    """The friction sheet on each Fin Ray finger's inner face, as on the stations' grippers.

    The face that squeezes an object grips; the fingertip's end and the outer face are bare TPU 95A, which slides
    on a board. Each pad body gets a thin box over the inner face of its collision hull (the largest set of
    near-coplanar facets facing the other finger), standing SHEET_PROUD off it and stopping SHEET_TIP short of the
    tip, with ``finray_sheet_friction`` and contact priority 2; the TPU hull takes ``finray_tpu_friction`` (else
    ``friction``) at priority 1, so it keeps its own friction against a board too.
    """
    source = arm.compile()
    data = mujoco.MjData(source)
    mujoco.mj_kinematics(source, data)
    grasp = data.site_xpos[source.site("grasp_site").id]
    wrist = data.xpos[source.body("link_6").id]
    for pad in meta["finger_pad_bodies"]:
        b = source.body(pad).id
        rot, origin = data.xmat[b].reshape(3, 3), data.xpos[b]
        meshes = [
            g
            for g in np.flatnonzero(
                (source.geom_bodyid == b)
                & (source.geom_type == mujoco.mjtGeom.mjGEOM_MESH)
            )
            if source.geom_contype[g] or source.geom_conaffinity[g]
        ]
        points = []
        for g in meshes:
            mesh = source.geom_dataid[g]
            start, count = source.mesh_vertadr[mesh], source.mesh_vertnum[mesh]
            world_points = (
                source.mesh_vert[start : start + count]
                @ data.geom_xmat[g].reshape(3, 3).T
                + data.geom_xpos[g]
            )
            points.append((world_points - origin) @ rot)
        points = np.concatenate(points)
        w, s = (wrist - origin) @ rot, (grasp - origin) @ rot
        long = (s - w) / np.linalg.norm(s - w)
        centre = points.mean(0)
        inward = (w + (centre - w).dot(long) * long) - centre
        inward -= inward.dot(long) * long
        inward /= np.linalg.norm(inward)
        # The contact face: the largest set of near-coplanar hull facets facing the other finger (the collision
        # is the mesh's convex hull; the Fin Ray flank is tilted, not square to the closing direction).
        from scipy.spatial import ConvexHull

        hull = ConvexHull(points)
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
        a, c = (face - mid) @ u, (face - mid) @ v
        # It reaches the tip's edge but not over it: the tip's end, which meets a board, stays bare TPU.
        a_max = a.max() - SHEET_TIP
        half = [(a_max - a.min()) / 2, (c.max() - c.min()) / 2, SHEET_THICKNESS / 2]
        at = mid + u * (a_max + a.min()) / 2 + v * (c.max() + c.min()) / 2
        at = at + normal * (
            SHEET_PROUD - SHEET_THICKNESS / 2
        )  # its outer surface SHEET_PROUD off the face
        xyzw = Rotation.from_matrix(np.column_stack([u, v, normal])).as_quat()
        tpu = arm.geom(source.geom(meshes[0]).name)
        sheet = arm.body(pad).add_geom(
            name=f"{pad}_friction_sheet",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=half,
            pos=at,
            quat=[xyzw[3], *xyzw[:3]],
            contype=tpu.contype,
            conaffinity=tpu.conaffinity,
            condim=max(4, tpu.condim),
            group=3,
            density=0,
            rgba=[0.1, 0.1, 0.1, 1],
        )
        sheet.friction = [
            float(gripper["finray_sheet_friction"]),
            *list(tpu.friction[1:]),
        ]
        if "torsional_friction" in gripper:
            sheet.friction[1] = float(gripper["torsional_friction"])
        # A pad clamping a thin flange over a patch resists rolling (condim 6).
        if "rolling_friction" in gripper:
            sheet.condim = 6
            sheet.friction[2] = float(gripper["rolling_friction"])
        sheet.solref, sheet.solimp = list(tpu.solref), list(tpu.solimp)
        sheet.priority = 2
        _finray_pad_visual(arm, pad, face, mid, u, v, normal, a_max)
        if "finray_tpu_friction" in gripper:
            for g in meshes:
                geom = arm.geom(source.geom(g).name)
                geom.friction[0] = float(gripper["finray_tpu_friction"])
                # Equal priorities take the larger friction, so without this a mu 1 board would win over the TPU.
                geom.priority = max(1, geom.priority)


#: The friction sheet as the cameras see it: a black grip pad on the grey TPU,
#: drawn this far off the TPU face (below the sheet's own SHEET_PROUD).
PAD_RGBA, PAD_OFFSETS = [0.06, 0.06, 0.06, 1.0], (0.00005, 0.00025)


def _finray_pad_visual(arm, pad, face, mid, u, v, normal, a_max) -> None:
    """A visual-only plate over the finger's inner face, the friction sheet's outline (the hull face's polygon up
    to ``a_max`` along the finger), so the cameras see the black grip pad. No mass, no contacts."""
    from scipy.spatial import ConvexHull

    a, c = (face - mid) @ u, (face - mid) @ v
    ring = np.column_stack([a, c])[
        ConvexHull(np.column_stack([a, c])).vertices
    ]  # counter-clockwise
    clipped = []  # keep a <= a_max (the sheet stops short of the tip)
    for p, q in zip(ring, np.roll(ring, -1, axis=0)):
        if p[0] <= a_max:
            clipped.append(p)
        if (p[0] - a_max) * (q[0] - a_max) < 0:
            t = (a_max - p[0]) / (q[0] - p[0])
            clipped.append(p + t * (q - p))
    poly = np.asarray(clipped)
    if len(poly) < 3:
        return
    n = len(poly)
    lo, hi = PAD_OFFSETS

    def to3(off):
        return mid + np.outer(poly[:, 0], u) + np.outer(poly[:, 1], v) + off * normal

    vert = np.vstack([to3(lo), to3(hi)])
    faces = [[0, i + 1, i] for i in range(1, n - 1)] + [
        [n, n + i, n + i + 1] for i in range(1, n - 1)
    ]
    for i in range(n):
        j = (i + 1) % n
        faces += [[i, j, n + j], [i, n + j, n + i]]
    mesh = arm.add_mesh(
        name=f"{pad}_grip_pad",
        uservert=vert.ravel().tolist(),
        userface=np.ravel(faces).tolist(),
    )
    arm.body(pad).add_geom(
        name=f"{pad}_grip_pad",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname=mesh.name,
        contype=0,
        conaffinity=0,
        group=2,
        density=0,
        rgba=PAD_RGBA,
    )


#: Link pairs whose collision hulls meet inside the arm's real range of motion. The YAM's link geoms are convex
#: hulls of the link meshes, and a hull fills the concave space the real wrist folds into: link 6's (the wrist
#: motor with the camera mount) meets link 4's at |joint5| = 1.02-1.22 rad and link 3's near 1.3, while the joint
#: and the stations' arms go to 1.57 (holding the sprinkler body upright, for one).
_WRIST_HULL_PAIRS = (("link_4", "link_6"), ("link_3", "link_6"))


def _wrist_hulls_pass(arm: mujoco.MjSpec) -> None:
    """Links 3 and 4 never collide with link 6 (the joint limits keep the real wrist clear of them)."""
    have = {frozenset((e.bodyname1, e.bodyname2)) for e in arm.excludes}
    bodies = {b.name for b in arm.bodies}
    for a, b in _WRIST_HULL_PAIRS:
        if {a, b} <= bodies and frozenset((a, b)) not in have:
            arm.add_exclude(bodyname1=a, bodyname2=b)


def _fingers_pass(arm: mujoco.MjSpec) -> None:
    """The two fingers never touch each other, so the finger joints' limit ends a close.

    Their collision hulls (and the friction sheets, standing proud) would meet at a reading of about 0.04, where
    the stations' fingers close to 0.011-0.016 on nothing, and leave every thin grasp (a towel fold, a tag, a
    utensil) a few millimetres wider than on the station.
    """
    model = arm.compile()

    def subtree(root):
        out = set()
        for b in range(model.nbody):
            x = b
            while x > 0 and x != root:
                x = int(model.body_parentid[x])
            if x == root:
                out.add(model.body(b).name)
        return out

    left = subtree(int(model.jnt_bodyid[model.joint("left_finger").id]))
    right = subtree(int(model.jnt_bodyid[model.joint("right_finger").id]))
    for a in sorted(left):
        for b in sorted(right):
            arm.add_exclude(bodyname1=a, bodyname2=b)


def _add_arm(spec, robot_component, side, mount, gripper: Mapping[str, Any]):
    path = robot_component.mjcf
    arm = _absolutize(mujoco.MjSpec.from_file(str(path)), path)
    arm.option.integrator = spec.option.integrator  # the world's integrator wins
    for key in list(arm.keys):
        arm.delete(key)
    for light in list(arm.lights):
        arm.delete(light)
    meta = robot_component.meta
    other = [s for s in SIDES if s != side][0]
    for name in meta["side_geoms"][other]:
        arm.delete(arm.geom(name))
    _apply_render(arm, robot_component)
    pad_bodies = set(meta["finger_pad_bodies"])
    for geom in arm.geoms:
        if geom.parent.name in pad_bodies and (geom.contype or geom.conaffinity):
            # A finite pad resists twisting about the contact normal (condim 4).
            geom.condim = max(4, geom.condim)
            if "friction" in gripper:
                geom.friction[0] = float(gripper["friction"])
            if "torsional_friction" in gripper:
                geom.friction[1] = float(gripper["torsional_friction"])
            if "rolling_friction" in gripper:
                # A pad clamping a thin flange (a coffee pod's rim) over a finite patch resists rolling about the
                # tangent axes as well as twisting (condim 6; the coefficient is the patch's lever arm, m).
                geom.condim = 6
                geom.friction[2] = float(gripper["rolling_friction"])
            if "solref_timeconst" in gripper:
                geom.solref[0] = float(gripper["solref_timeconst"])
                geom.priority = 1
            if "solimp" in gripper:
                _set_solimp(geom, gripper["solimp"])
                geom.priority = 1
    if "finray_sheet_friction" in gripper:
        _finray_sheets(arm, meta, gripper)
    _fingers_pass(arm)
    _wrist_hulls_pass(arm)
    for index, equality in enumerate(arm.equalities):
        if not equality.name:
            equality.name = f"finger_coupling_{index}"
    if "stiffness" in gripper:
        actuator = arm.actuator("gripper")
        actuator.gainprm[0] = float(gripper["stiffness"])
        actuator.biasprm[1] = -float(gripper["stiffness"])
    if gripper.get("drive", "position") == "force_limited":
        # A stiff position servo whose force is capped at 2 squeeze (the
        # coupled finger presses with half of it); Physics moves its target
        # toward the command at most max_speed, so a blocked gripper squeezes
        # at the cap and a free one moves at the station's speed.
        actuator = arm.actuator("gripper")
        kp = float(gripper.get("stiffness", 1.0e4))
        kd = float(gripper.get("damping", 50.0))
        actuator.gainprm[0] = kp
        actuator.biasprm[:3] = [0.0, -kp, -kd]
        squeeze = 2 * float(gripper["squeeze_n"])
        actuator.forcerange = [-squeeze, squeeze]
        actuator.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
    # Rest the base mesh on the mounting surface whatever the model's origin.
    source = arm.compile()
    data = mujoco.MjData(source)
    mujoco.mj_kinematics(source, data)
    bottom = math.inf
    for geom in np.flatnonzero(
        (source.geom_bodyid == source.body("arm").id)
        & (source.geom_type == mujoco.mjtGeom.mjGEOM_MESH)
    ):
        mesh = source.geom_dataid[geom]
        start, count = source.mesh_vertadr[mesh], source.mesh_vertnum[mesh]
        vertices = (
            source.mesh_vert[start : start + count]
            @ data.geom_xmat[geom].reshape(3, 3).T
            + data.geom_xpos[geom]
        )
        bottom = min(bottom, float(vertices[:, 2].min()))
    if not math.isfinite(bottom):
        raise ValueError("The robot needs a base mesh on its 'arm' body")
    position = (*mount["position"][:2], mount["position"][2] - bottom)
    frame = spec.worldbody.add_frame(
        name=f"{side}_base", pos=position, quat=_wxyz(mount["quat_xyzw"])
    )
    spec.attach(arm, prefix=f"{side}/", frame=frame)
    return position


def model_sha256(model: mujoco.MjModel) -> str:
    """SHA-256 of the compiled model (MJB bytes): any change to its physics shows."""
    buffer = np.zeros(mujoco.mj_sizeModel(model), dtype=np.uint8)
    mujoco.mj_saveModel(model, None, buffer)
    return hashlib.sha256(buffer.tobytes()).hexdigest()


def _build_position(pose: Pose, surface: float):
    """A layout pose usable at build time: open heights rest on the table."""
    position, quat = pose
    position = tuple(float(v) for v in position)
    if math.isnan(position[2]):
        position = (position[0], position[1], surface)
    return position, quat


#: The dust pan's handle hinge (``dustpan_hinge``): the handle's collision hulls
#: (the ones the fingers grip), the roll axis's height in the pan frame (m), the
#: handle body's mass (kg) and inertia (kg m^2), the hinge's range (deg) and
#: armature (kg m^2).
DUSTPAN_HANDLE_GEOMS = ("collision_0", "collision_1")
DUSTPAN_HANDLE_Z, DUSTPAN_HANDLE_MASS, DUSTPAN_HANDLE_INERTIA = 0.076, 0.005, 2e-6
DUSTPAN_HINGE_RANGE_DEG, DUSTPAN_HINGE_ARMATURE = 20.0, 1e-4


def _dustpan_hinge(spec, setting: Mapping[str, Any]) -> None:
    """Physics option ``dustpan_hinge``: the dust pan's handle on a stiff hinge about its long axis.

    The real pan's tray rolls a few degrees against its handle in the Fin Ray grip and so stays flat on the mat;
    a rigid pan held by a slightly rolled wrist rides on one lip corner and the beans pass under it. The handle's
    hulls move onto a body hinged to the tray about the pan's +y axis (+-20 deg) with ``stiffness`` (N m/rad,
    default 5) and ``damping`` (N m s/rad, default 0.1).
    """
    body = spec.body("dustpan")
    z = DUSTPAN_HANDLE_Z
    handle = body.add_body(name="dustpan_handle", pos=[0, 0, z])
    handle.explicitinertial = True
    handle.mass = DUSTPAN_HANDLE_MASS
    handle.inertia = [DUSTPAN_HANDLE_INERTIA] * 3
    r = DUSTPAN_HINGE_RANGE_DEG
    r = r if spec.compiler.degree else math.radians(r)  # in the spec's angle unit
    joint = handle.add_joint(
        name="dustpan/handle_roll",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[0, 1, 0],
        armature=DUSTPAN_HINGE_ARMATURE,
        range=[-r, r],
        limited=mujoco.mjtLimited.mjLIMITED_TRUE,
    )
    for attr, default in (("stiffness", 5.0), ("damping", 0.1)):
        # MuJoCo 4: [linear, then higher-order terms]
        value = np.array(getattr(joint, attr), dtype=float)
        value.flat[0] = float(setting.get(attr, default))
        setattr(joint, attr, value if value.size > 1 else float(value))
    for n in DUSTPAN_HANDLE_GEOMS:
        g = spec.geom(f"dustpan/{n}")
        kw = {
            a: getattr(g, a)
            for a in (
                "type",
                "meshname",
                "quat",
                "contype",
                "conaffinity",
                "condim",
                "friction",
                "solref",
                "solimp",
                "solmix",
                "priority",
                "margin",
                "gap",
                "group",
                "rgba",
                "size",
            )
        }
        pos = list(g.pos)
        spec.delete(g)
        handle.add_geom(
            name=f"dustpan/{n}", pos=[pos[0], pos[1], pos[2] - z], mass=0, **kw
        )


def _add_object(spec, obj, pose: Pose, bundle: AssetBundle, material=None):
    position, quat = pose
    if obj.primitive is not None:
        body = spec.worldbody.add_body(
            name=obj.name, pos=position, quat=_wxyz(quat), mocap=obj.kind == "kinematic"
        )
        p = obj.primitive
        shape = p["type"]
        collide = int(obj.kind != "static")
        kwargs = dict(
            name=f"{obj.name}/geom",
            rgba=p.get("rgba", (0.7, 0.7, 0.7, 1)),
            mass=float(p.get("mass", 0.05)) if collide else 0.0,
            contype=collide,
            conaffinity=collide,
            friction=obj.friction or (0.8, 0.005, 0.0001),
        )
        if shape == "box":
            body.add_geom(
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[s / 2 for s in p["size"]],
                **kwargs,
            )
        elif shape == "sphere":
            body.add_geom(
                type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[p["radius"], 0, 0], **kwargs
            )
        else:
            raise ValueError(f"{obj.name}: unknown primitive {shape!r}")
        if obj.kind == "rigid":
            body.add_freejoint(name=f"{obj.name}/free")
        return
    component = bundle.component("objects", obj.asset)
    if material is not None and material.model == "bristle_pad":
        child = parts_.bristle_pad_spec(component, material, _absolutize)
        # A flex attached through a translated frame collapses (MuJoCo 4.0):
        # build at the origin; placement moves the free joint.
        position, quat = (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)
    else:
        child = _absolutize(
            mujoco.MjSpec.from_file(str(component.mjcf)), component.mjcf
        )
        if material is not None:
            parts_.apply_rigid(child, material)
    root = child.body("object")
    for geom in child.geoms:
        if obj.friction is not None:
            geom.friction = obj.friction
        if obj.kind == "static":
            geom.contype = geom.conaffinity = 0
            geom.mass = 0
    frame = spec.worldbody.add_frame(pos=position, quat=_wxyz(quat))
    body = frame.attach_body(root, prefix=f"{obj.name}/")
    attached = body.name
    body.name = obj.name
    for flex in spec.flexes:  # pinned flex nodes name their parent body
        for names in (flex.nodebody, flex.vertbody):
            for i, name in enumerate(names):
                if name == attached:
                    names[i] = obj.name
    if obj.kind == "kinematic":
        body.mocap = True
    if obj.kind == "rigid":
        body.add_freejoint(name=f"{obj.name}/free")


def repair_collision_normals(model: mujoco.MjModel) -> None:
    """Orient convex polygon normals outward from their full outlines.

    MuJoCo can leave mirrored polygon winding reversed and derives each normal
    from only three vertices; both can push contacts into an object (upstream
    issues 3604 and 3691). Only collision polygon data changes.
    """
    colliding = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
    meshes = np.unique(
        model.geom_dataid[colliding & (model.geom_type == mujoco.mjtGeom.mjGEOM_MESH)]
    )
    for mesh in meshes:
        first, count = model.mesh_polyadr[mesh], model.mesh_polynum[mesh]
        if not count:
            continue
        polygons = slice(first, first + count)
        starts = model.mesh_polyvertadr[polygons]
        sizes = model.mesh_polyvertnum[polygons]
        indices = model.mesh_polyvert[starts[0] : starts[-1] + sizes[-1]]
        offsets = starts - starts[0]
        first_vertex = model.mesh_vertadr[mesh]
        vertices = model.mesh_vert[
            first_vertex : first_vertex + model.mesh_vertnum[mesh]
        ].astype(float)
        points = vertices[indices] - vertices.mean(axis=0)
        following = np.arange(len(indices)) + 1
        following[offsets + sizes - 1] = offsets
        normals = np.add.reduceat(np.cross(points, points[following]), offsets)
        lengths = np.linalg.norm(normals, axis=1)
        if np.any(lengths == 0) or not np.isfinite(lengths).all():
            raise ValueError(f"Degenerate collision polygon in {model.mesh(mesh).name}")
        normals /= lengths[:, None]
        centers = np.add.reduceat(points, offsets) / sizes[:, None]
        inward = np.einsum("ij,ij->i", normals, centers) < 0
        normals[inward] *= -1
        for start, size in zip(offsets[inward], sizes[inward], strict=True):
            indices[start + 1 : start + size] = indices[start + 1 : start + size][
                ::-1
            ].copy()
        model.mesh_polynormal[polygons] = normals


def _arm_indices(model, side) -> ArmIndices:
    names = [*_ARM_JOINTS, "left_finger", "right_finger"]
    joints = np.array([model.joint(f"{side}/{n}").id for n in names])
    actuators = np.array(
        [model.actuator(f"{side}/{n}").id for n in [*_ARM_JOINTS, "gripper"]]
    )
    if not np.array_equal(model.actuator_trnid[actuators, 0], joints[:7]):
        raise ValueError(f"{side}: actuators must drive joint1..6 and left_finger")
    if np.any(model.actuator_biastype[actuators] != mujoco.mjtBias.mjBIAS_AFFINE):
        raise ValueError(f"{side}: expected position actuators")
    closed, opened = model.jnt_range[joints[6]]
    return ArmIndices(
        joints,
        model.jnt_qposadr[joints].copy(),
        model.jnt_dofadr[joints].copy(),
        actuators,
        float(closed),
        float(opened),
        model.body(f"{side}/arm").id,
    )


#: Raiden's v3 calibration boards hook over the end of each arm base's plate and are located by two 5.5 mm pins,
#: 20 mm apart, in the plate's round hole and the slot beside it. The bundle's station places them at the v2
#: board's marker pose, which leaves the pins 4.6 mm behind those holes. Per station and board, the move onto the
#: pins, in the station's frame (m), from the meshes' pin and hole axes. The right board then follows the right
#: arm's calibrated base like any fixture bolted to it (station.RIGHT_BASE_FIXTURES).
BOARD_PIN_CORRECTION: dict[str, dict[str, tuple[float, float, float]]] = {
    "yam_default": {
        "board_left": (0.0002, -0.0046, 0.0),
        "board_right": (-0.0003, -0.0046, 0.0),
    },
}


def _seat_boards(station_spec: mujoco.MjSpec, station: str) -> None:
    """Move the station's calibration boards onto their locating pins (BOARD_PIN_CORRECTION)."""
    corrections = BOARD_PIN_CORRECTION.get(station, {})
    for geom in station_spec.geoms:
        for prefix, offset in corrections.items():
            if geom.name.startswith(prefix):
                geom.pos = np.asarray(geom.pos, dtype=float) + np.asarray(offset)


def _object_contact(
    model: mujoco.MjModel, objects: Mapping[str, int], setting: Any
) -> int:
    """Physics option ``object_contact``: a rigid object's collision geoms govern their contacts.

    ``{"object": name, "friction": mu, "priority": 3, "solref": [...], "solimp": [...]}`` (or a list of them):
    every collision geom of the object takes contact priority ``priority`` (default 3, above a flex's 2) with
    sliding friction ``friction`` and, if given, ``solref`` / ``solimp``. PlaceTeaBagInTeapot sets the teapot to
    friction 0.3 (paper on cast iron) with the bag's stiff contact, so the tea bag (friction 1.5 against the
    fingers) slides down into the infuser instead of wedging under the lid. Returns the number of geoms changed.
    """
    settings = setting if isinstance(setting, (list, tuple)) else [setting]
    n = 0
    for s in settings:
        if "object" not in s:
            raise ValueError("object_contact: each setting needs an 'object'")
        body = objects.get(str(s["object"]))
        if body is None or s.get("friction") is None:
            continue
        root = model.body_rootid[body]
        for g in range(model.ngeom):
            if model.body_rootid[model.geom_bodyid[g]] == root and (
                model.geom_contype[g] or model.geom_conaffinity[g]
            ):
                model.geom_priority[g] = int(s.get("priority", 3))
                model.geom_friction[g, 0] = float(s["friction"])
                if s.get("solref") is not None:
                    model.geom_solref[g] = s["solref"]
                if s.get("solimp") is not None:
                    model.geom_solimp[g, : len(s["solimp"])] = s["solimp"]
                n += 1
    return n


def build_world(
    task: TaskSpec,
    bundle: AssetBundle,
    layout: Mapping[str, Pose],
    *,
    camera_size: tuple[int, int] | None = None,
    robot: str | None = None,
    materials: Mapping[str, Any] | None = None,
    markers: bool = False,
) -> World:
    """Compile the task's world with objects at ``layout`` (instance -> pose).

    ``robot`` replaces the task's robot (a ``robots/<id>`` in the bundle);
    ``materials`` replaces the pinned materials of some objects (candidates
    while fitting; recordings then stamp the candidates' hashes).
    """
    robot_id = robot or task.robot
    station_component = bundle.component("stations", task.station)
    robot_component = bundle.component("robots", robot_id)
    station = station_component.meta
    physics = task.effective_physics()

    spec = mujoco.MjSpec()
    spec.modelname = f"raiden_sim/{task.name}"
    spec.option.timestep = float(physics["timestep"])
    spec.option.integrator = getattr(
        mujoco.mjtIntegrator, f"mjINT_{physics['integrator'].upper()}"
    )
    spec.option.cone = getattr(mujoco.mjtCone, f"mjCONE_{physics['cone'].upper()}")
    spec.option.impratio = float(physics["impratio"])
    spec.option.gravity = physics["gravity"]
    spec.option.solver = getattr(mujoco.mjtSolver, f"mjSOL_{physics['solver'].upper()}")
    spec.option.jacobian = getattr(
        mujoco.mjtJacobian, f"mjJAC_{physics['jacobian'].upper()}"
    )
    spec.option.iterations = int(physics["iterations"])
    spec.option.tolerance = float(physics["tolerance"])
    if not physics["multiccd"]:
        # MuJoCo 4 resolves a contact patch by default (so resting scanned
        # props do not keep turning); a task may opt out.
        spec.option.disableflags |= mujoco.mjtDisableBit.mjDSBL_MULTICCD
    spec.worldbody.add_light(
        name="key", pos=(0, -1, 3), dir=(0, 0.3, -1), diffuse=(0.8, 0.8, 0.8)
    )
    # MuJoCo 4's Filament (PBR) renderer reads its settings from custom
    # numerics; the classic renderer ignores them.
    for name, value in FILAMENT.items():
        spec.add_numeric(name=name, data=[float(value)])

    station_spec = _absolutize(
        mujoco.MjSpec.from_file(str(station_component.mjcf)), station_component.mjcf
    )
    _seat_boards(station_spec, task.station)
    spec.worldbody.add_frame().attach_body(
        station_spec.body("station"), prefix="station/"
    )
    mounts = {
        side: _add_arm(
            spec, robot_component, side, station["arm_mounts"][side], task.gripper
        )
        for side in SIDES
    }
    if markers:  # the base boards' printed ArUco grids (rd calibrate --sim)
        from raiden_sim.world.markers import add_board_markers

        add_board_markers(spec)
    materials = {**task.materials(), **dict(materials or {})}
    surface = float(station["work_surface_z"])
    for obj in task.objects:
        material = materials.get(obj.name)
        if obj.kind == "deformable":
            parts_.add_deformable(
                spec, obj, bundle.component("objects", obj.asset), material, _absolutize
            )
        elif obj.kind == "granular":
            parts_.add_granular(spec, obj, bundle, material, _absolutize)
        elif obj.kind != "field":
            _add_object(
                spec, obj, _build_position(layout[obj.name], surface), bundle, material
            )
    if physics.get("dustpan_hinge"):
        _dustpan_hinge(spec, physics["dustpan_hinge"])
    # The sprinkler cap's thread as a constraint (raiden_sim.world.thread)
    if physics.get("thread_nut"):
        from raiden_sim.world.thread import add_thread_nut

        add_thread_nut(spec, task, bundle, physics["thread_nut"])
    fields = {}
    for obj in task.objects:
        if obj.kind != "field":
            continue
        support = task.object(obj.support)
        component = bundle.component("objects", support.asset)
        height = parts_.surface_height(component, _absolutize)
        extent = tuple(float(v) for v in materials[obj.name].params["extent"])
        cells = parts_.field_decal(
            spec, obj, materials[obj.name], spec.body(obj.support), extent, height
        )
        fields[obj.name] = {
            "support": obj.support,
            "cloth": obj.cloth,
            "extent": extent,
            "cells": cells,
            "height": height,
            "dry_rgb": parts_.mean_texture_rgb(component, _absolutize),
        }

    cameras: dict[str, CameraSpec] = {}
    rig = [
        (name, "scene", None, entry) for name, entry in station["cameras"].items()
    ] + [
        (entry["name"], f"{side}_wrist", f"{side}/{entry['parent_body']}", entry)
        for side, entry in robot_component.meta["wrist_cameras"].items()
    ]
    for name, role, parent, entry in rig:
        width, height = camera_size or tuple(entry["resolution"])
        K = _scaled_intrinsics(entry["K"], entry["resolution"], width, height)
        pose = np.asarray(
            entry.get("world_from_camera") or entry["parent_from_camera"], dtype=float
        )
        body = spec.worldbody if parent is None else spec.body(parent)
        _add_camera(body, name, pose, K, width, height)
        hide = tuple(f"{role.split('_')[0]}/{g}" for g in entry.get("hide_geoms", []))
        if parent is not None:
            # A wrist camera never sees its own mount, as on the stations: a calibrated pose can put the lens
            # 10-20 mm behind the mount's front edge, inside a renderer's near plane or not.
            side = role.split("_")[0]
            hide += tuple(
                g.name
                for g in spec.geoms
                if g.name.startswith(f"{side}/wristcam_")
                and g.name.endswith(f"_{side}")
                and g.group in VISIBLE_GROUPS
                and g.name not in hide
            )
        cameras[name] = CameraSpec(name, role, parent, pose, K, width, height, hide)

    # Offscreen framebuffer large enough for every camera.
    spec.visual.global_.offwidth = max(c.width for c in cameras.values())
    spec.visual.global_.offheight = max(c.height for c in cameras.values())
    model = spec.compile()
    fingers_only = [o.name for o in task.objects if o.robot_contact == "fingers"]
    if fingers_only:
        finger_roots = {
            model.jnt_bodyid[model.joint(f"{side}/{f}").id]
            for side in SIDES
            for f in ("left_finger", "right_finger")
        }

        def in_finger(body):
            while body > 0:
                if body in finger_roots:
                    return True
                body = model.body_parentid[body]
            return False

        links = [
            model.body(b).name
            for b in range(model.nbody)
            if model.body(b).name.split("/")[0] in SIDES and not in_finger(b)
        ]
        for name in fingers_only:
            for link in links:
                spec.add_exclude(bodyname1=name, bodyname2=link)
        model = spec.compile()
    kinematic = [o.name for o in task.objects if o.kind == "kinematic"]
    if kinematic:
        # Keep fixtures from colliding with the station or each other.
        immovable = {
            model.body(i).name for i in range(model.nbody) if model.body_weldid[i] == 0
        } | set(kinematic)
        for first, second in sorted(
            {tuple(sorted((k, b))) for k in kinematic for b in immovable if k != b}
        ):
            spec.add_exclude(bodyname1=first, bodyname2=second)
        model = spec.compile()
    repair_collision_normals(model)

    arms = {side: _arm_indices(model, side) for side in SIDES}
    home = model.qpos0.copy()
    for side, idx in arms.items():
        home[idx.qpos[:6]] = 0.0  # YAM rest pose, the station's home
        for name, end in (("left_finger", 1), ("right_finger", 0)):
            joint = model.joint(f"{side}/{name}")
            home[joint.qposadr[0]] = joint.range[end]
    objects = {
        o.name: model.body(o.name).id
        for o in task.objects
        if o.kind not in ("deformable", "granular", "field")
    }
    if physics.get("object_contact"):
        _object_contact(model, objects, physics["object_contact"])
    parts = parts_.resolve_parts(model, task, materials)
    digest = model_sha256(model)
    provenance = {
        "task": {"name": task.name, "sha256": task.sha256},
        "station": {
            "id": task.station,
            "sha256": bundle.component_sha256("stations", task.station),
        },
        "robot": {
            "id": robot_id,
            "sha256": bundle.component_sha256("robots", robot_id),
        },
        "objects": {
            o.name: {
                "asset": o.asset,
                "sha256": bundle.component_sha256("objects", o.asset),
            }
            if o.asset
            else {"primitive": dict(o.primitive)}
            if o.primitive
            else {
                "variants": {
                    v: bundle.component_sha256("objects", v)
                    for v in materials[o.name].params["variants"]
                }
            }
            if o.kind == "granular"
            else {}
            for o in task.objects
        },
        "materials": {name: m.provenance() for name, m in materials.items()},
        "model_sha256": digest,
        "physics": physics,
        "gripper": dict(task.gripper),
        "arm_bases": {side: list(map(float, pos)) for side, pos in mounts.items()},
    }
    world = World(
        model,
        task,
        MappingProxyType(arms),
        MappingProxyType(objects),
        MappingProxyType(cameras),
        station,
        robot_component.meta,
        home,
        MappingProxyType(provenance),
        MappingProxyType(parts),
        MappingProxyType(materials),
        MappingProxyType(fields),
    )
    from raiden_sim.world.placement import place

    placed = place(world, layout, home, seed=0)
    return dataclasses.replace(
        world, home_qpos=placed.qpos, home_mocap=MappingProxyType(placed.mocap)
    )


def build_task_world(
    task: TaskSpec,
    bundle: AssetBundle,
    *,
    camera_size: tuple[int, int] | None = None,
    robot: str | None = None,
    materials: Mapping[str, Any] | None = None,
    markers: bool = False,
) -> World:
    """The task's world compiled at its canonical layout (seed 0).

    Episodes move objects to their own layouts with
    :func:`raiden_sim.world.placement.place`, so the compiled model (and
    ``model_sha256``) is the same for every layout of a task.
    """
    from raiden_sim.world.layout import ic_frames, sample_layout

    station = bundle.component("stations", task.station).meta
    layout = sample_layout(
        task.layout, station, 0, ic_frames=ic_frames(task, bundle), bundle=bundle
    )
    return build_world(
        task,
        bundle,
        layout,
        camera_size=camera_size,
        robot=robot,
        materials=materials,
        markers=markers,
    )
