"""Initial object poses: fixed, sampled in regions, or from an IC bank.

``layout.sampler: fixed``::

    poses:
      cube: {xy: [-0.1548, -0.1302], height: 0.145, quat_xyzw: [0, 0, 0, 1]}

``layout.sampler: regions`` samples placements in order. Each placement draws
its origin uniformly (by area) inside a convex region until its footprint
circle clears the table edges and every earlier placement by ``clearance``::

    frame: left_arm_base           # region vertices are in this frame
    clearance: 0.025               # metres between footprints and table edges
    attempts: 256
    regions: {tree: [[x, y], ...], cups: [[x, y], ...]}
    placements:
      mug_tree: {region: tree, radius: 0.105, height: 0.0, yaw: 0}
      mug_red: {region: cups, radius: 0.075, height: 0.002, yaw: uniform}

``height`` is above the station's work surface.

``layout.sampler: bank`` takes the initial conditions of a bank in the asset
bundle (``ic_banks/<bank>.json``, schema ``raiden_sim.ic_bank/1``: per
configuration, each object's pose in the left arm's base frame); seed ``n``
selects configuration ``n mod N``::

    bank: toast_bread_id
    objects:                       # task object -> the bank's object kind
      toaster: {kind: toaster}
      board: {kind: board}
      bread: {kind: bread, support: board}   # rests on the board, not the table
      beans: {kind: pile}                    # an area: its centre and radius
      fork_2: {name: fork_2}                 # one of several of a kind
      mug_white_2: {name: white_2, optional: true}   # not in every configuration
      mug_red: {name: red_1, hangs_on: mug_tree}     # may start hanging on the tree

Bank poses are in the IC fitter's frame of each object; ``ic_frames`` (from
each asset's ``object.json`` ``ic_frame``, identity where it has none) maps
them into the asset's frame. Objects within ``upright_deg`` of upright keep only
their heading (the asset frame rests flat), on the face the bank shows: one
within ``upright_deg`` of upside down (a tool turned over) rests turned 180 deg
about its x axis; others, like a mug lying on its side, keep the full
orientation. Heights are left to :func:`raiden_sim.world.placement.place`
(NaN here), which rests each object on what lies below it, after its
``support``. An ``optional`` object the configuration does not have is listed
in ``Layout.absent`` (placement parks it out of play).
A ``hangs_on`` object whose fitted origin is at least ``hang_above_m``
(default 0.03 m) above the work surface keeps its fitted pose relative to that
object (``Layout.hung``): a mug already hanging on the tree stays on its peg.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

Pose = tuple[tuple[float, float, float], tuple[float, float, float, float]]
#: Where an optional object a configuration lacks waits: this far under the work
#: surface, under the table's centre line, 0.15 m apart in x (out of every camera's view).
OFFSTAGE_BELOW, OFFSTAGE_SPACING = 0.45, 0.15


def offstage(station: Mapping[str, Any], k: int = 0) -> tuple[float, float, float]:
    """World position of the ``k``-th absent object (finite: the world compiles it there)."""
    table = station.get("table") or {}
    return (
        OFFSTAGE_SPACING * k,
        float(table.get("center_y", 0.0)),
        float(station["work_surface_z"]) - OFFSTAGE_BELOW,
    )


class Layout(dict):
    """Poses by object name, plus what a bank sampler knows beyond poses."""

    def __init__(
        self,
        poses=(),
        *,
        areas=None,
        supports=None,
        condition=None,
        absent=None,
        hung=None,
    ):
        super().__init__(poses)
        self.areas: dict[str, float] = dict(areas or {})  # name -> radius (m)
        self.supports: dict[str, str] = dict(supports or {})  # name -> support
        self.condition: dict[str, Any] | None = condition
        # optional objects this configuration does not have (placement parks them)
        self.absent: set[str] = set(absent or ())
        # name -> (support, the support's fitted world z): kept at its fitted pose
        # relative to the support, wherever the support comes to rest
        self.hung: dict[str, tuple[str, float]] = dict(hung or {})


def _cross(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


class ConvexRegion:
    """A convex polygon sampled uniformly by triangle area."""

    def __init__(self, vertices):
        points = sorted(set(map(lambda p: tuple(map(float, p)), vertices)))
        if len(points) < 3:
            raise ValueError("A region needs at least three distinct vertices")

        def chain(values):
            result = []
            for point in values:
                while len(result) >= 2 and _cross(result[-2], result[-1], point) <= 0:
                    result.pop()
                result.append(point)
            return result

        hull = tuple(chain(points)[:-1] + chain(list(reversed(points)))[:-1])
        if set(hull) != set(points):
            raise ValueError("Region vertices must form a convex polygon")
        self.vertices = hull

    def sample(self, rng: random.Random):
        a = self.vertices[0]
        triangles = list(zip(self.vertices[1:-1], self.vertices[2:]))
        weights = [_cross(a, b, c) for b, c in triangles]
        b, c = rng.choices(triangles, weights=weights, k=1)[0]
        u, v = math.sqrt(rng.random()), rng.random()
        return tuple(
            (1 - u) * a[i] + u * (1 - v) * b[i] + u * v * c[i] for i in range(2)
        )


def _yaw_quat(yaw: float) -> tuple[float, float, float, float]:
    return (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))


def _turned_quat(yaw: float) -> tuple[float, float, float, float]:
    """Heading ``yaw`` on the other face: Rz(yaw) @ Rx(180 deg), whose x axis points along ``yaw``."""
    return (math.cos(yaw / 2), math.sin(yaw / 2), 0.0, 0.0)


def _quat(entry: Mapping[str, Any]) -> tuple[float, float, float, float]:
    if "quat_xyzw" in entry:
        q = np.asarray(entry["quat_xyzw"], dtype=float)
        return tuple((q / np.linalg.norm(q)).tolist())
    return _yaw_quat(math.radians(float(entry.get("yaw_deg", 0.0))))


def _base_to_world(station: Mapping[str, Any], frame: str):
    mount = station["arm_mounts"][frame.split("_")[0]]
    rotation = Rotation.from_quat(mount["quat_xyzw"]).as_matrix()
    if not np.allclose(rotation[2], [0, 0, 1]):
        raise ValueError("Layout frames need a vertical arm base")
    T = np.eye(4)
    T[:3, :3] = rotation
    T[:3, 3] = mount["position"]
    return T


BANK_SCHEMA = "raiden_sim.ic_bank/1"


def load_bank(name: str, bundle) -> tuple[dict[str, Any], str]:
    """The bundle's IC bank ``ic_banks/<name>.json`` and the SHA-256 of its file."""
    import hashlib
    import json

    if bundle is None:
        raise ValueError(f"IC bank {name!r}: needs the asset bundle (bundle=...)")
    raw = bundle.file(f"ic_banks/{name}.json").read_bytes()
    bank = json.loads(raw)
    if bank.get("schema") != BANK_SCHEMA:
        raise ValueError(f"IC bank {name}: not a {BANK_SCHEMA} file")
    if bank.get("coordinate_frame") != "left_arm_base" or bank.get("units") != "metres":
        raise ValueError(f"IC bank {name}: expected left_arm_base poses in metres")
    return bank, hashlib.sha256(raw).hexdigest()


def ic_frames(task, bundle) -> dict[str, np.ndarray]:
    """Per task object, ``M_object_from_fitter`` from its asset's ``ic_frame``."""
    frames = {}
    for obj in task.objects:
        if obj.asset:
            meta = bundle.component("objects", obj.asset).meta
            if "ic_frame" in meta:
                frames[obj.name] = np.asarray(meta["ic_frame"]["M_object_from_fitter"])
    return frames


def _sample_bank(layout, station, seed, ic_frames, bundle) -> Layout:
    bank, digest = load_bank(layout["bank"], bundle)
    configurations = bank["configurations"]
    configuration = configurations[seed % len(configurations)]
    condition = {
        "bank": layout["bank"],
        "bank_sha256": digest,
        "distribution": bank.get("distribution"),
        "configuration": configuration["id"],
        "index": seed % len(configurations),
        # The seed of the configuration's random draws (grains, spills, start states): the
        # evaluations' seed for it, which stays with it whatever else the bank holds.
        "seed": configuration.get("seed", seed % len(configurations)),
        "demo": configuration.get("demo"),
    }
    return layout_from_entries(
        layout,
        station,
        configuration["objects"],
        ic_frames,
        condition,
        label=f"IC bank {layout['bank']} {configuration['id']}",
    )


def layout_from_entries(
    layout, station, entries, ic_frames, condition=None, *, label="initial condition"
) -> Layout:
    """A layout from IC bank object entries in the left arm's base frame.

    Each entry has ``kind`` (and ``name``) and ``T_base_object`` (4x4, the IC
    fitter's frame of the object); an area (a bean pile, a spill) also has
    ``area_radius_m``.
    """
    world_from_base = _base_to_world(station, "left_arm_base")
    upright = math.radians(float(layout.get("upright_deg", 10.0)))
    hang_above = float(layout.get("hang_above_m", 0.03))
    surface = float(station["work_surface_z"])
    by_kind: dict[str, list] = {}
    for entry in entries:
        by_kind.setdefault(entry["kind"], []).append(entry)
    poses, areas, supports, absent, hangs, fitted_z = {}, {}, {}, set(), {}, {}
    for name, spec in layout["objects"].items():
        if "name" in spec:  # one of several of a kind, by the bank's instance name
            found = [e for e in entries if e.get("name") == spec["name"]]
        else:
            found = by_kind.get(spec["kind"], [])
        if not found and spec.get("optional"):
            poses[name] = (offstage(station, len(absent)), (0.0, 0.0, 0.0, 1.0))
            absent.add(name)
            continue
        if len(found) != 1:
            raise ValueError(
                f"{label}: expected one {spec.get('name') or spec['kind']!r}, "
                f"found {len(found)}"
            )
        entry = found[0]
        T = np.asarray(entry["T_base_object"], dtype=float)
        if "area_radius_m" in entry:
            areas[name] = float(entry["area_radius_m"])
        else:
            M = np.asarray(ic_frames.get(name, np.eye(4)), dtype=float)
            T = T @ np.linalg.inv(M)
        T = world_from_base @ T
        R = T[:3, :3]
        fitted_z[name] = float(T[2, 3])
        hanging = bool(spec.get("hangs_on")) and T[2, 3] - surface >= hang_above
        if not hanging and (
            math.acos(min(1.0, abs(float(R[2, 2])))) <= upright or name in areas
        ):
            yaw = math.atan2(R[1, 0], R[0, 0])
            quat = _yaw_quat(yaw) if R[2, 2] > 0 else _turned_quat(yaw)
        else:
            quat = tuple(Rotation.from_matrix(R).as_quat().tolist())
        z = float(T[2, 3]) if hanging else math.nan
        poses[name] = ((float(T[0, 3]), float(T[1, 3]), z), quat)
        if hanging:
            hangs[name] = spec["hangs_on"]
            supports[name] = spec["hangs_on"]
        elif spec.get("support"):
            supports[name] = spec["support"]
    hung = {}
    for name, on in hangs.items():
        if on not in fitted_z:
            raise ValueError(
                f"{label}: {name} hangs on {on!r}, which it does not place"
            )
        hung[name] = (on, fitted_z[on])
    return Layout(
        poses,
        areas=areas,
        supports=supports,
        condition=condition,
        absent=absent,
        hung=hung,
    )


def sample_layout(
    layout: Mapping[str, Any],
    station: Mapping[str, Any],
    seed: int,
    *,
    ic_frames: Mapping[str, Any] | None = None,
    bundle=None,
) -> Layout:
    """World poses ``(position, quat_xyzw)`` for every placed object.

    A bank layout reads its bank from ``bundle`` (an
    :class:`raiden_sim.assets.AssetBundle`), the bundle the world is built from.
    """
    surface = float(station["work_surface_z"])
    sampler = layout.get("sampler", "fixed")
    if sampler == "bank":
        return _sample_bank(layout, station, seed, ic_frames or {}, bundle)
    if sampler == "fixed":
        return Layout(
            {
                name: (
                    (
                        *map(float, entry["xy"]),
                        surface + float(entry.get("height", 0.0)),
                    ),
                    _quat(entry),
                )
                for name, entry in layout["poses"].items()
            }
        )
    if sampler != "regions":
        raise ValueError(f"Unknown layout sampler {sampler!r}")
    frame = layout.get("frame", "world")
    if frame == "world":
        to_world = lambda xy: xy  # noqa: E731
    elif frame in ("left_arm_base", "right_arm_base"):
        mount = station["arm_mounts"][frame.split("_")[0]]
        rotation = Rotation.from_quat(mount["quat_xyzw"]).as_matrix()
        if not np.allclose(rotation[2], [0, 0, 1]):
            raise ValueError("Region frames need a vertical arm base")
        origin = np.asarray(mount["position"][:2])
        to_world = lambda xy: np.asarray(xy) @ rotation[:2, :2].T + origin  # noqa: E731
    else:
        raise ValueError(f"Unknown layout frame {frame!r}")
    regions = {
        name: ConvexRegion([tuple(to_world(v)) for v in vertices])
        for name, vertices in layout["regions"].items()
    }
    clearance = float(layout.get("clearance", 0.0))
    attempts = int(layout.get("attempts", 256))
    half = station["table"]["half_size"]
    center_y = float(station["table"]["center_y"])

    def on_table(xy, radius):
        return (
            abs(xy[0]) + radius + clearance <= half[0]
            and abs(xy[1] - center_y) + radius + clearance <= half[1]
        )

    rng = random.Random(seed)
    placed: list[tuple[tuple[float, float], float]] = []
    poses = Layout()
    for name, entry in layout["placements"].items():
        radius = float(entry["radius"])
        for _ in range(attempts):
            xy = regions[entry["region"]].sample(rng)
            if not on_table(xy, radius):
                continue
            if any(
                math.dist(xy, other) < radius + r + clearance for other, r in placed
            ):
                continue
            break
        else:
            raise RuntimeError(f"Could not place {name} with the required clearance")
        placed.append((xy, radius))
        yaw = entry.get("yaw", 0)
        quat = (
            _yaw_quat(rng.uniform(-math.pi, math.pi))
            if yaw == "uniform"
            else _yaw_quat(math.radians(float(yaw)))
        )
        poses[name] = (
            (float(xy[0]), float(xy[1]), surface + float(entry.get("height", 0.0))),
            quat,
        )
    return poses
