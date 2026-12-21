"""Put a layout into the world: joint positions for every object.

Rigid objects take their pose through the free joint, kinematic ones through
mocap, flexes through their node slides (the rest shape moved rigidly), and
grains are scattered in their area. A height the layout leaves open (NaN, as
the bank sampler does) is found by resting the object on whatever lies below
it: the table, or objects placed before it (a ``supports`` entry orders the
object after its support). Each object is dropped by ``GAP`` onto the highest
surface under any of its collision points. An object hung on a support
(``Layout.hung``) keeps its fitted height relative to the support's, wherever
the support came to rest, and is then moved straight out of whatever it starts
inside (``_clear``): a fitted pose often has a mug's handle a few millimetres
into its peg's collision hull, which the first physics step would throw it out
of. An optional object the configuration lacks (``Layout.absent``) waits under
the table top, out of the cameras' view, with its collisions off and gravity
compensated; placing it in a later episode restores both.
"""

from __future__ import annotations

import math
import random
import weakref
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from raiden_sim.world.layout import offstage
from raiden_sim.world.objects import (
    PARK,
    PARK_SPACING,
    Parts,
    geom_points,
    object_points,
)

GAP = 0.001  # m above the support
# A hung object starting inside its support or an object placed before it (MuJoCo's own contacts, collision hulls) is
# moved out along the deepest contact's normal until no contact is deeper than CLEAR_TOL. Translation only, so the
# fitted orientation stays; at most CLEAR_MAX in all (a pose that far in is not a fit to repair, and is left as is).
CLEAR_TOL = 0.0005  # m: shallower contacts are resting contact
CLEAR_MAX = 0.03  # m
_DOWN = np.array([0.0, 0.0, -1.0])
_HIGH = 1.5  # m, where an object waits while its height is found
# Each model's original contact bits and gravity compensation of the geoms and
# bodies placement has switched off for an absent object, by id(model), with a
# weak reference to the model: a later model that reuses a freed one's id starts
# afresh instead of taking the freed model's values.
_SAVED: dict[int, tuple[weakref.ref, dict[str, dict[int, Any]]]] = {}


def _saved(model) -> dict[str, dict[int, Any]]:
    entry = _SAVED.get(id(model))
    if entry is None or entry[0]() is not model:
        entry = _SAVED[id(model)] = (weakref.ref(model), {"geoms": {}, "bodies": {}})
    return entry[1]


def _stage(world, parts: Parts, present: bool) -> None:
    """An object's collisions and gravity on (as compiled) or off (parked)."""
    m = world.model
    if parts.body < 0:
        if not present:
            raise ValueError(f"{parts.name}: only body-backed objects can be absent")
        return
    saved = _saved(m)
    bodies = [b for b in range(m.nbody) if m.body_rootid[b] == parts.body]
    for g in np.flatnonzero(np.isin(m.geom_bodyid, bodies)):
        g = int(g)
        saved["geoms"].setdefault(
            g, (int(m.geom_contype[g]), int(m.geom_conaffinity[g]))
        )
        m.geom_contype[g], m.geom_conaffinity[g] = (
            saved["geoms"][g] if present else (0, 0)
        )
    for b in bodies:
        saved["bodies"].setdefault(b, float(m.body_gravcomp[b]))
        m.body_gravcomp[b] = saved["bodies"][b] if present else 1.0
    if not present and not m.ngravcomp:
        raise ValueError(
            f"{parts.name}: absent objects need a model with gravity compensation"
        )


@dataclass
class Placed:
    qpos: np.ndarray
    mocap: dict[str, tuple[np.ndarray, np.ndarray]]  # name -> (pos, quat wxyz)
    grains: dict[str, int]  # granular object -> grains in play
    areas: dict[str, tuple[np.ndarray, float]]  # name -> (centre xyz, radius)
    cleared: dict[str, np.ndarray] = field(
        default_factory=dict
    )  # hung object -> the shift _clear gave it (m)


def _wxyz(quat_xyzw) -> np.ndarray:
    x, y, z, w = quat_xyzw
    return np.array([w, x, y, z], dtype=float)


def _order(names, supports: Mapping[str, str]) -> list[str]:
    done: list[str] = []

    def visit(name, path=()):
        if name in done:
            return
        if name in path:
            raise ValueError(f"Support cycle through {name}")
        if name in supports:
            visit(supports[name], (*path, name))
        done.append(name)

    for name in names:
        visit(name)
    return done


class _Scene:
    """A scratch copy of the world for finding resting heights."""

    def __init__(self, world, qpos):
        self.world = world
        self.model = world.model
        self.data = mujoco.MjData(self.model)
        self.data.qpos[:] = qpos
        self.support_geoms: list[int] = []
        station = [
            b
            for b in range(self.model.nbody)
            if self.model.body(b).name.startswith("station")
        ]
        self.forward()
        # Only the station's work surfaces hold objects, not camera mounts above.
        top = float(world.station["work_surface_z"]) + 0.03
        self._add_bodies(station)
        self.support_geoms = [
            g
            for g in self.support_geoms
            if geom_points(self.model, self.data, g)[:, 2].max() <= top
        ]

    def forward(self):
        mujoco.mj_kinematics(self.model, self.data)
        if self.model.nflex:
            mujoco.mj_flex(self.model, self.data)

    def _add_bodies(self, bodies):
        for geom in np.flatnonzero(np.isin(self.model.geom_bodyid, list(bodies))):
            if self.model.geom_contype[geom] or self.model.geom_conaffinity[geom]:
                self.support_geoms.append(int(geom))

    def add_support(self, parts: Parts):
        if parts.body >= 0:
            bodies = [
                b
                for b in range(self.model.nbody)
                if b == parts.body or self.model.body_parentid[b] == parts.body
            ]
            self._add_bodies(bodies)

    def surface_below(self, points: np.ndarray) -> np.ndarray:
        """Highest support surface z under each point (-inf where none)."""
        m, d = self.model, self.data
        boxes = []
        for geom in self.support_geoms:
            corners = geom_points(m, d, geom)
            boxes.append((geom, corners[:, :2].min(0), corners[:, :2].max(0)))
        top = np.full(len(points), -np.inf)
        for i, point in enumerate(points):
            start = np.array([point[0], point[1], _HIGH - 0.2])
            for geom, lo, hi in boxes:
                if np.any(point[:2] < lo - 1e-3) or np.any(point[:2] > hi + 1e-3):
                    continue
                if m.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
                    hit = mujoco.mj_rayMesh(m, d, geom, start, _DOWN)
                else:
                    hit = mujoco.mju_rayGeom(
                        d.geom_xpos[geom],
                        d.geom_xmat[geom],
                        m.geom_size[geom],
                        start,
                        _DOWN,
                        m.geom_type[geom],
                    )
                if hit >= 0:
                    top[i] = max(top[i], start[2] - hit)
        return top


def _sample(points: np.ndarray, limit: int = 160) -> np.ndarray:
    if len(points) <= limit:
        return points
    low = points[np.argsort(points[:, 2])[: limit // 2]]
    rest = points[:: max(1, len(points) // (limit // 2))]
    return np.concatenate([low, rest])


def _set_pose(world, parts: Parts, qpos, mocap, pos, quat_xyzw):
    pos = np.asarray(pos, dtype=float)
    if parts.kind == "deformable":
        R = Rotation.from_quat(quat_xyzw).as_matrix()
        target = parts.node_rest @ R.T + pos
        delta = target - parts.node_rest
        qpos[parts.node_qpos] = np.einsum("nij,nj->ni", parts.node_axes, delta)
    elif parts.free_qpos >= 0:
        qpos[parts.free_qpos : parts.free_qpos + 3] = pos
        qpos[parts.free_qpos + 3 : parts.free_qpos + 7] = _wxyz(quat_xyzw)
    elif world.model.body_mocapid[parts.body] >= 0:
        mocap[parts.name] = (pos.copy(), _wxyz(quat_xyzw))


def _apply_mocap(scene, world, mocap):
    for name, (pos, quat) in mocap.items():
        slot = world.model.body_mocapid[world.parts[name].body]
        scene.data.mocap_pos[slot], scene.data.mocap_quat[slot] = pos, quat


def _scatter(rng, centre, radius, count, spacing):
    """Grain centres uniform in a disc, at least ``spacing`` apart when possible."""
    points: list[np.ndarray] = []
    for _ in range(count):
        best = None
        for _ in range(64):
            r, a = radius * math.sqrt(rng.random()), rng.uniform(0, 2 * math.pi)
            xy = centre[:2] + r * np.array([math.cos(a), math.sin(a)])
            gap = min((np.linalg.norm(xy - p) for p in points), default=np.inf)
            if gap >= spacing:
                best = xy
                break
            if best is None or gap > best[1]:
                best = (xy, gap)
        points.append(best if isinstance(best, np.ndarray) else best[0])
    return points


def place(world, layout, qpos_base: np.ndarray, *, seed: int = 0) -> Placed:
    """Joint positions (and mocap poses) that realise ``layout`` in ``world``."""
    qpos = qpos_base.copy()
    mocap: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    supports = getattr(layout, "supports", {})
    areas_in = getattr(layout, "areas", {})
    absent = sorted(getattr(layout, "absent", ()))
    hung = getattr(layout, "hung", {})
    order = _order([o.name for o in world.task.objects], supports)
    for name in order:  # before the scratch scene lists what objects can rest on
        if world.parts[name].body >= 0 or name in absent:
            _stage(world, world.parts[name], name not in absent)
    scene = _Scene(world, qpos)
    rng = random.Random(seed)
    grains: dict[str, int] = {}
    areas: dict[str, tuple[np.ndarray, float]] = {}
    placed_z: dict[str, float] = {}
    cleared: dict[str, np.ndarray] = {}
    m = world.model
    placed_bodies = {b for b in range(m.nbody) if m.body(b).name.startswith("station")}
    for name in order:
        parts = world.parts[name]
        pos, quat = layout[name]
        pos = np.array(pos, dtype=float)
        if name in absent:
            spot = offstage(world.station, absent.index(name))
            _set_pose(world, parts, qpos, mocap, spot, (0.0, 0.0, 0.0, 1.0))
            continue
        if name in hung:
            support, fitted = hung[name]
            pos[2] += placed_z[support] - fitted
        if parts.kind == "field":
            centre = pos.copy()
            centre[2] = float(scene.surface_below(centre[None])[0])
            areas[name] = (centre, float(areas_in.get(name, 0.0)))
            continue
        if parts.kind == "granular":
            grains[name], centre, radius = _place_grains(
                world, scene, parts, qpos, pos, areas_in.get(name, 0.05), rng
            )
            areas[name] = (centre, radius)
            continue
        if math.isnan(pos[2]):
            _set_pose(world, parts, qpos, mocap, (pos[0], pos[1], _HIGH), quat)
            scene.data.qpos[:] = qpos
            _apply_mocap(scene, world, mocap)
            scene.forward()
            points = _sample(object_points(world.model, scene.data, parts))
            below = scene.surface_below(points)
            if not np.isfinite(below).any():
                raise ValueError(f"{name}: nothing to rest on under it")
            lift = float(
                np.max(below[np.isfinite(below)] - points[np.isfinite(below), 2])
            )
            pos[2] = _HIGH + lift + GAP
        _set_pose(world, parts, qpos, mocap, pos, quat)
        if name in hung and parts.body >= 0:
            shift = _clear(world, scene, parts, qpos, mocap, pos, quat, placed_bodies)
            if np.any(shift):
                pos = pos + shift
                _set_pose(world, parts, qpos, mocap, pos, quat)
                cleared[name] = shift
        placed_z[name] = float(pos[2])
        if parts.body >= 0:
            placed_bodies.update(_bodies(world.model, parts.body))
        scene.data.qpos[:] = qpos
        _apply_mocap(scene, world, mocap)
        scene.forward()
        scene.add_support(parts)
    return Placed(qpos, mocap, grains, areas, cleared)


def _bodies(model, root: int) -> list[int]:
    return [b for b in range(model.nbody) if model.body_rootid[b] == root]


def _deepest(world, scene, parts: Parts, own, qpos, mocap, pos, quat, placed_bodies):
    """(depth, normal) of the deepest contact between the object at ``pos`` and ``placed_bodies``: depth > 0 inside,
    the normal pointing the way the object would come out."""
    m, d = world.model, scene.data
    _set_pose(world, parts, qpos, mocap, pos, quat)
    d.qpos[:] = qpos
    _apply_mocap(scene, world, mocap)
    mujoco.mj_fwdPosition(m, d)
    deepest, normal = 0.0, None
    for k in range(d.ncon):
        c = d.contact[k]
        b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
        # the frame's normal points from geom1 to geom2: the object moves along it when it is geom2
        if b2 in own and b1 in placed_bodies:
            sign = 1.0
        elif b1 in own and b2 in placed_bodies:
            sign = -1.0
        else:
            continue
        if -c.dist > deepest:
            deepest, normal = (
                -float(c.dist),
                sign * np.asarray(c.frame[:3], dtype=float),
            )
    return deepest, normal


# the straight moves tried when pushing along contact normals does not get a hung object out (a peg pinched inside a
# handle reports contacts on opposite sides): the 26 axis, edge and corner directions of a cube
_DIRS = np.array([v for v in np.ndindex(3, 3, 3) if v != (1, 1, 1)], dtype=float) - 1.0
_DIRS /= np.linalg.norm(_DIRS, axis=1, keepdims=True)


def _clear(
    world, scene, parts: Parts, qpos, mocap, pos, quat, placed_bodies
) -> np.ndarray:
    """The translation that takes a hung object out of the support and objects placed before it (``placed_bodies``),
    as MuJoCo's contacts (collision hulls, what the physics sees) report it. First the deepest contact is pushed out
    along its normal, round after round, until none is deeper than CLEAR_TOL. When that does not settle (contacts on
    opposite sides), the shortest straight move along one of 26 directions that clears every contact. Zero when the
    object starts clear, or when nothing within CLEAR_MAX clears it (the fitted pose is then kept)."""
    own = set(_bodies(world.model, parts.body))

    def probe(shift):
        return _deepest(
            world, scene, parts, own, qpos, mocap, pos + shift, quat, placed_bodies
        )

    shift = np.zeros(3)
    try:
        depth, normal = probe(shift)
        if depth <= CLEAR_TOL:
            return shift
        for _ in range(40):
            shift = shift + normal * (depth + CLEAR_TOL / 2)
            if np.linalg.norm(shift) > CLEAR_MAX:
                break
            depth, normal = probe(shift)
            if depth <= CLEAR_TOL:
                return shift
        best = None
        for u in _DIRS:
            lo, hi = 0.0, None
            for t in np.arange(
                0.001, CLEAR_MAX + 1e-9, 0.001
            ):  # first clear millimetre, then bisected to 0.1 mm
                if best is not None and t >= best[0]:
                    break
                if probe(u * t)[0] <= CLEAR_TOL:
                    hi = t
                    break
                lo = t
            if hi is None:
                continue
            while hi - lo > 1e-4:
                mid = (lo + hi) / 2
                lo, hi = (lo, mid) if probe(u * mid)[0] <= CLEAR_TOL else (mid, hi)
            best = (hi, u)
        return best[1] * best[0] if best else np.zeros(3)
    finally:
        _set_pose(world, parts, qpos, mocap, pos, quat)


def _grain_area(p, centre, radius, rng) -> tuple[np.ndarray, float]:
    """The episode's scatter disc: the layout's, or its radius drawn from ``radius_mix`` and its centre shifted by
    ``centre_jitter`` (no random draws when neither is set)."""
    centre = np.array(centre, dtype=float)
    if p.get("radius_mix"):
        mix = [(float(w), float(lo), float(hi)) for w, lo, hi in p["radius_mix"]]
        u, acc = rng.random() * sum(w for w, _, _ in mix), 0.0
        for w, lo, hi in mix:
            acc += w
            if u <= acc:
                break
        radius = rng.uniform(lo, hi)
    if p.get("centre_jitter"):
        centre[:2] += [
            rng.gauss(0.0, p["centre_jitter"]),
            rng.gauss(0.0, p["centre_jitter"]),
        ]
    return centre, float(radius)


def _place_grains(
    world, scene, parts: Parts, qpos, centre, radius, rng
) -> tuple[int, np.ndarray, float]:
    """Grains scattered in their disc; returns how many are in play and the disc (centre, radius) they used."""
    p = parts.material.params
    lo, hi = (int(c) for c in p["count"])
    count = rng.randint(lo, hi)
    centre, radius = _grain_area(p, centre, radius, rng)
    model = world.model
    xys = _scatter(rng, centre, radius, count, float(p["spacing"]))
    for i, body in enumerate(parts.grains):
        adr = parts.grain_qpos[i]
        geom = parts.grain_geoms[i]
        if i >= count:
            park = PARK + np.array(
                [(i % 10) * PARK_SPACING, (i // 10) * PARK_SPACING, 0]
            )
            qpos[adr : adr + 3], qpos[adr + 3 : adr + 7] = park, (1, 0, 0, 0)
            model.geom_contype[geom] = model.geom_conaffinity[geom] = 0
            model.body_gravcomp[body] = 1.0
            continue
        model.geom_contype[geom] = model.geom_conaffinity[geom] = 1
        model.body_gravcomp[body] = 0.0
        yaw = rng.uniform(-math.pi, math.pi)
        quat = (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))
        qpos[adr : adr + 3] = (xys[i][0], xys[i][1], _HIGH)
        qpos[adr + 3 : adr + 7] = _wxyz(quat)
        scene.data.qpos[:] = qpos
        scene.forward()
        points = geom_points(model, scene.data, geom)
        below = scene.surface_below(points)
        finite = np.isfinite(below)
        if not finite.any():
            raise ValueError(f"{parts.name}: grain {i} has nothing below it")
        lift = float(np.max(below[finite] - points[finite, 2]))
        qpos[adr + 2] = _HIGH + lift + GAP
    return count, centre, radius
