"""A thin-walled cup's collision for a bundle object (a ``rigid`` material's ``cup_wall``).

CoACD splits a cup's wall into a handful of convex pieces whose inner faces are chords: mug_blue's ten wall hulls
reach 35-38 mm from the axis where the drawn wall is at 40.3 mm, a 7.5 mm thick, faceted wall with V creases
between pieces on the inside. A finger inside the rim wedges in those creases (80-410 N of summed normal force in
replays of the operators' righting grasps, against a 50 N squeeze). This replaces the object's wall and bottom hulls
with ``segments`` slabs between ``r_in`` and ``r_out`` around the cup's axis (each 360/segments degrees, so the inner
polygon's creases are shallow) and a bottom disc, keeping the hulls named in ``keep`` (the handle).

Parameters (object frame, m): axis "x" | "y" | "z" (the cup's axis, bottom at the low end), centre [a, b] (the axis'
other two coordinates), r_in, r_out, range [lo, hi] along the axis (bottom outside to rim), bottom (disc thickness),
segments, keep [geom names].
"""

from __future__ import annotations

from typing import Any, Mapping

import mujoco
import numpy as np

_AXES = {"x": (0, 1, 2), "y": (1, 2, 0), "z": (2, 0, 1)}


def _place(axis: str, along: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    a, i, j = _AXES[axis]
    out = np.zeros((len(along), 3))
    out[:, a], out[:, i], out[:, j] = along, u, v
    return out


def wall_pieces(p: Mapping[str, Any]) -> list[np.ndarray]:
    """Vertices of each convex piece: the wall slabs, then the bottom disc."""
    (cu, cv), r_in, r_out = p["centre"], float(p["r_in"]), float(p["r_out"])
    lo, hi = (float(x) for x in p["range"])
    n, bottom = int(p["segments"]), float(p["bottom"])
    pieces = []
    for k in range(n):
        th = 2 * np.pi * np.array([k, k + 1]) / n
        ring = [(r, t) for r in (r_in, r_out) for t in th]
        u = np.array([cu + r * np.cos(t) for r, t in ring] * 2)
        v = np.array([cv + r * np.sin(t) for r, t in ring] * 2)
        along = np.repeat([lo + bottom, hi], len(ring))
        pieces.append(_place(p["axis"], along, u, v))
    th = 2 * np.pi * np.arange(n) / n
    u = np.tile(cu + r_out * np.cos(th), 2)
    v = np.tile(cv + r_out * np.sin(th), 2)
    pieces.append(_place(p["axis"], np.repeat([lo, lo + bottom], n), u, v))
    return pieces


def apply_cup_wall(child: mujoco.MjSpec, p: Mapping[str, Any], name: str) -> None:
    """Swap ``child``'s colliding geoms (all but ``keep``) for the thin wall, with the first one's contact fields."""
    colliding = [g for g in child.geoms if g.contype or g.conaffinity]
    if not colliding:
        raise ValueError(f"{name}: no colliding geoms to replace")
    keep = set(p.get("keep", ()))
    missing = keep - {g.name for g in colliding}
    if missing:
        raise ValueError(
            f"{name}: cup_wall keeps geoms the object does not have: {sorted(missing)}"
        )
    t = colliding[0]
    fields = dict(
        contype=t.contype,
        conaffinity=t.conaffinity,
        group=t.group,
        friction=list(t.friction),
        solref=list(t.solref),
        solimp=list(t.solimp),
        condim=t.condim,
        priority=t.priority,
        margin=t.margin,
        gap=t.gap,
        rgba=list(t.rgba),
    )
    body = child.body("object")
    for g in colliding:
        if g.name not in keep:
            child.delete(g)
    for k, vert in enumerate(wall_pieces(p)):
        mesh = child.add_mesh(name=f"cup_wall_{k}")
        mesh.uservert = np.ravel(vert).tolist()
        body.add_geom(
            name=f"cup_wall_{k}",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=f"cup_wall_{k}",
            mass=0,
            density=0,
            **fields,
        )
