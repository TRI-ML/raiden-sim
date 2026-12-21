"""Task objects beyond rigid bodies: flexes, grains and surface fields.

Each is built from the bundle's geometry and a pinned material
(:mod:`raiden_sim.world.materials`), always at a canonical pose: flexes at the world
origin (MuJoCo 4.0 collapses a flex attached through a translated frame), and
grains at parking spots below the table. :mod:`raiden_sim.world.placement` then puts
everything where the layout says by writing joint positions, so the compiled
model, and its hash, do not depend on the layout.

After compilation :func:`resolve_parts` records, per object, the model
addresses placement and logging need (:class:`Parts`).
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from raiden_sim.world.materials import Material

_EMPTY_I = np.zeros(0, dtype=int)
_EMPTY_F = np.zeros((0, 3))
#: Collision bits (contype, conaffinity) of a brush head and its bristle pad:
#: each collides with the default 1/1 geoms but not with the other.
HEAD_BITS, PAD_BITS = (2, 1), (4, 1)
#: Render group of collision-only geometry (hidden by MuJoCo's default options).
COLLISION_GROUP = 3
#: Grains wait here (world frame) while an episode uses fewer than all of them.
PARK = np.array([0.0, 1.5, 0.05])
PARK_SPACING = 0.02


@dataclass(frozen=True)
class Parts:
    """Model addresses of one task object."""

    name: str
    kind: str
    body: int = -1  # root body of body-backed objects
    free_qpos: int = -1  # qpos address of its free joint
    flex: int = -1
    node_qpos: np.ndarray = field(default_factory=lambda: _EMPTY_I.reshape(0, 3))
    node_axes: np.ndarray = field(default_factory=lambda: np.zeros((0, 3, 3)))
    node_rest: np.ndarray = field(default_factory=lambda: _EMPTY_F)
    grains: np.ndarray = field(default_factory=lambda: _EMPTY_I)
    grain_qpos: np.ndarray = field(default_factory=lambda: _EMPTY_I)
    grain_geoms: np.ndarray = field(default_factory=lambda: _EMPTY_I)
    material: Material | None = None


def _fmt(values) -> str:
    return " ".join(f"{float(v):.9g}" for v in np.ravel(values))


def _contact_xml(p, contype: int = 1, conaffinity: int = 1) -> str:
    return (
        f'<contact selfcollide="none" condim="{int(p["condim"])}" '
        f'friction="{_fmt(p["friction"])}" solref="{_fmt(p["solref"])}" '
        f'solimp="{_fmt(p["solimp"])}" priority="{int(p["priority"])}" '
        f'contype="{contype}" conaffinity="{conaffinity}"/>'
    )


def _attach_flex(spec: mujoco.MjSpec, xml: str, prefix: str) -> None:
    child = mujoco.MjSpec.from_string(xml)
    spec.attach(child, prefix=prefix, frame=spec.worldbody.add_frame())


def add_deformable(spec, obj, component, material: Material, absolutize) -> None:
    """A flex for ``obj`` with its rest shape at the world origin."""
    p = material.params
    mass = float(p["mass"] if p["mass"] is not None else component.meta["mass_kg"])
    rgba = _fmt([*mean_texture_rgb(component, absolutize), 1.0])
    visual = (
        _visual_mesh(component, absolutize)
        if material.model in ("flex_volume", "flex_pad")
        else None
    )
    fit = None
    if material.model == "flex_volume":
        flex = component.meta.get("flex")
        if not flex:
            raise ValueError(
                f"{obj.asset}: the bundle object has no flex surface (object.json 'flex')"
            )
        surface = os.path.abspath(component.root / flex["surface"])
        if int(p.get("subdivide", 0)):
            surface = _subdivided_surface(surface, int(p["subdivide"]))
        if float(p.get("inset", 0.0)):
            surface = _inset_surface(surface, float(p["inset"]))
        # With a visual mesh to skin, the coarse surface is collision-only geometry.
        group = COLLISION_GROUP if visual else 0
        xml = f"""<mujoco><compiler angle="radian"/><worldbody>
<flexcomp name="{obj.name}" type="mesh" file="{surface}" dim="3" dof="{p.get("dof", "trilinear")}"
  origin="{_fmt(flex["origin"])}" cellcount="{_fmt(p["cellcount"])}" mass="{mass:.9g}"
  radius="{float(p["radius"]):.9g}" rgba="{rgba}" group="{group}">
  <elasticity young="{float(p["young"]):.9g}" poisson="{float(p["poisson"]):.9g}"
    damping="{float(p["damping"]):.9g}" yield="{float(p["yield"]):.9g}"/>
  {_contact_xml(p)}
</flexcomp></worldbody></mujoco>"""
    elif material.model == "flex_pad":
        size, count = np.asarray(p["size"], dtype=float), [int(c) for c in p["count"]]
        spacing = size / (np.asarray(count) - 1)
        group = COLLISION_GROUP if visual else 0
        # The visual mesh is stretched to the pad's box: the fitted thickness is
        # where the real fingers meet the stack, which the scan does not show.
        fit = (
            np.array([-size[0] / 2, -size[1] / 2, 0.0]),
            np.array([size[0] / 2, size[1] / 2, size[2]]),
        )
        xml = f"""<mujoco><compiler angle="radian"/><worldbody>
<flexcomp name="{obj.name}" type="grid" dim="3" count="{count[0]} {count[1]} {count[2]}"
  spacing="{_fmt(spacing)}" pos="0 0 {size[2] / 2:.9g}" dof="{p.get("dof", "trilinear")}"
  cellcount="{_fmt(p["cellcount"])}" mass="{mass:.9g}" radius="{float(p["radius"]):.9g}"
  rgba="{rgba}" group="{group}">
  <elasticity young="{float(p["young"]):.9g}" poisson="{float(p["poisson"]):.9g}"
    damping="{float(p["damping"]):.9g}" yield="{float(p["yield"]):.9g}"/>
  {_contact_xml(p)}
</flexcomp></worldbody></mujoco>"""
    else:
        raise ValueError(f"{obj.name}: {material.model} is not a deformable model")
    _attach_flex(spec, xml, f"{obj.name}/")
    if material.model == "flex_volume" and float(p.get("mass_axis_bias", 0.0)):
        _bias_node_mass(spec, f"{obj.name}/{obj.name}_", float(p["mass_axis_bias"]))
    if visual:
        _add_skin(
            spec,
            obj.name,
            xml,
            *visual,
            fit=fit,
            smooth=bool(p.get("skin_smooth", False)),
        )


def _bias_node_mass(spec: mujoco.MjSpec, prefix: str, bias: float) -> None:
    """Reweight a trilinear flex's node bodies (names starting ``prefix``) by 1 + bias * u, u = the node's x scaled
    to -1 .. 1 over the lattice (the rest shape sits at the world origin in the object frame), keeping their total."""
    nodes = [b for b in spec.bodies if b.name.startswith(prefix)]
    if not nodes:
        raise ValueError(f"no flex node bodies named {prefix}*")
    x = np.array([b.pos[0] for b in nodes])
    u = (x - (x.max() + x.min()) / 2) / max((x.max() - x.min()) / 2, 1e-12)
    mass = np.array([b.mass for b in nodes])
    weighted = mass * np.clip(1.0 + bias * u, 0.02, None)
    weighted *= mass.sum() / weighted.sum()
    for b, w in zip(nodes, weighted):
        b.mass = float(w)


def _subdivided_surface(path: str, levels: int) -> str:
    """A copy of the OBJ surface ``path`` with each triangle split into four at its edge midpoints, ``levels``
    times (the shape is unchanged: new vertices lie on the old edges). Vertices and faces only. Written once."""
    import hashlib
    import tempfile

    out = (
        Path(tempfile.gettempdir())
        / f"raiden_sim_subdiv_{hashlib.sha1(f'{path}:{levels}'.encode()).hexdigest()[:12]}.obj"
    )
    if out.exists():
        return str(out)
    lines = Path(path).read_text().splitlines()
    verts = [[float(v) for v in ln.split()[1:4]] for ln in lines if ln.startswith("v ")]
    faces = [
        [int(w.split("/")[0]) - 1 for w in ln.split()[1:4]]
        for ln in lines
        if ln.startswith("f ")
    ]
    for _ in range(levels):
        mid, new = {}, []

        def m(a, b):
            key = (min(a, b), max(a, b))
            if key not in mid:
                mid[key] = len(verts)
                verts.append([(x + y) / 2 for x, y in zip(verts[a], verts[b])])
            return mid[key]

        for a, b, c in faces:
            ab, bc, ca = m(a, b), m(b, c), m(c, a)
            new += [[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]]
        faces = new
    body = [f"v {x:.9g} {y:.9g} {z:.9g}" for x, y, z in verts] + [
        f"f {a + 1} {b + 1} {c + 1}" for a, b, c in faces
    ]
    tmp = out.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text("\n".join(body) + "\n")
    tmp.replace(out)
    return str(out)


def _inset_surface(path: str, inset: float) -> str:
    """A copy of the closed OBJ surface ``path`` with each vertex moved ``inset`` inward along its (area-weighted)
    normal, at most 40% of the way to the opposite side (a ray cast inward), so thin seams cannot turn inside out.
    Written once per inset."""
    import hashlib
    import tempfile

    out = (
        Path(tempfile.gettempdir())
        / f"raiden_sim_inset_{hashlib.sha1(f'{path}:{inset}'.encode()).hexdigest()[:12]}.obj"
    )
    if out.exists():
        return str(out)
    lines = Path(path).read_text().splitlines()
    verts = np.array(
        [[float(v) for v in ln.split()[1:4]] for ln in lines if ln.startswith("v ")]
    )
    faces = np.array(
        [
            [int(w.split("/")[0]) - 1 for w in ln.split()[1:4]]
            for ln in lines
            if ln.startswith("f ")
        ]
    )
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    face_n = np.cross(
        b - a, c - a
    )  # outward for the bundle's flex surfaces (positive tets from the origin)
    normals = np.zeros_like(verts)
    for k in range(3):
        np.add.at(normals, faces[:, k], face_n)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    # inward ray from each vertex: distance to the nearest other triangle it hits (Moller-Trumbore)
    e1, e2 = b - a, c - a
    depth = np.full(len(verts), np.inf)
    for i, (v, n) in enumerate(zip(verts, -normals)):
        h = np.cross(n, e2)
        det = (e1 * h).sum(1)
        ok = np.abs(det) > 1e-14
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        s_ = v - a
        u = (s_ * h).sum(1) * inv
        q = np.cross(s_, e1)
        w = (n * q).sum(1) * inv
        t_ = (e2 * q).sum(1) * inv
        hit = (
            ok & (u >= 0) & (w >= 0) & (u + w <= 1) & (t_ > 1e-6) & ~(faces == i).any(1)
        )
        if hit.any():
            depth[i] = t_[hit].min()
    verts -= normals * np.minimum(inset, 0.4 * depth)[:, None]
    it = iter(verts)
    body = [
        f"v {' '.join(f'{c:.9g}' for c in next(it))}" if ln.startswith("v ") else ln
        for ln in lines
    ]
    tmp = out.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text("\n".join(body) + "\n")
    tmp.replace(out)
    return str(out)


def _read_obj(path) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Vertices, texture coordinates (per vertex, or None) and triangles of an OBJ file.

    A vertex used with several texture coordinates is split, as a skin has one
    texture coordinate per vertex; polygons are fanned into triangles.
    """
    positions, uvs, corners, faces = [], [], {}, []
    with open(path) as handle:
        for line in handle:
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "v":
                positions.append([float(v) for v in parts[1:4]])
            elif parts[0] == "vt":
                uvs.append([float(v) for v in parts[1:3]])
            elif parts[0] == "f":
                ids = []
                for corner in parts[1:]:
                    fields = corner.split("/")
                    v = int(fields[0])
                    t = int(fields[1]) if len(fields) > 1 and fields[1] else 0
                    key = (
                        v - 1 if v > 0 else len(positions) + v,
                        t - 1 if t > 0 else (len(uvs) + t if t else -1),
                    )
                    ids.append(corners.setdefault(key, len(corners)))
                faces += [[ids[0], ids[i], ids[i + 1]] for i in range(1, len(ids) - 1)]
    keys = sorted(corners, key=corners.get)
    vert = np.array([positions[v] for v, _ in keys])
    texcoord = None
    if uvs and all(t >= 0 for _, t in keys):
        texcoord = np.array([uvs[t] for _, t in keys])
    return vert, texcoord, np.array(faces, dtype=int)


def _visual_mesh(component, absolutize):
    """The object's visual mesh (a non-colliding mesh geom of group 2): its OBJ file, the
    geom's pose in the object frame, and its base-colour texture file, or None."""
    child = absolutize(mujoco.MjSpec.from_file(str(component.mjcf)), component.mjcf)
    for geom in child.geoms:
        if (
            geom.type != mujoco.mjtGeom.mjGEOM_MESH
            or geom.group != 2
            or geom.contype
            or geom.conaffinity
        ):
            continue
        mesh = child.mesh(geom.meshname)
        if mesh is None or not mesh.file.lower().endswith(".obj"):
            continue
        texture = None
        material = child.material(geom.material) if geom.material else None
        if material is not None:
            name = material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB]
            if name and child.texture(name) is not None:
                texture = child.texture(name).file
        return (
            mesh.file,
            np.array(geom.pos),
            np.array(geom.quat),
            np.array(mesh.scale),
            texture,
        )
    return None


def _lattice_weights(
    nodes: np.ndarray, points: np.ndarray, quadratic: bool = False
) -> np.ndarray:
    """(P, N) weights of a trilinear flex's nodes for points in its rest frame.

    MuJoCo interpolates a ``dof="trilinear"`` flex piecewise over the uniform
    node lattice (cellcount cells per axis); these weights reproduce its vertex
    positions to 1e-9 m. Points outside the lattice extrapolate from the
    nearest cell, so a visual mesh a little larger than the flex surface keeps
    its shape. ``quadratic``: a ``dof="quadratic"`` flex, three nodes per cell
    and axis (ends and middle), weighted by the quadratic Lagrange basis.
    """
    grid = [np.unique(np.round(nodes[:, a], 9)) for a in range(3)]
    index = {tuple(np.round(n, 9)): i for i, n in enumerate(nodes)}
    weights = np.zeros((len(points), len(nodes)))
    if quadratic:
        basis = (
            lambda s: 2 * (s - 0.5) * (s - 1),
            lambda s: -4 * s * (s - 1),
            lambda s: 2 * s * (s - 0.5),
        )
        for k, point in enumerate(points):
            cell, local = [], []
            for a in range(3):
                g = grid[a]
                cells = (len(g) - 1) // 2
                t = (point[a] - g[0]) / (g[-1] - g[0]) * cells
                i = int(np.clip(np.floor(t), 0, cells - 1))
                cell.append(2 * i)
                local.append(t - i)
            for ix in range(3):
                for iy in range(3):
                    for iz in range(3):
                        node = index[
                            (
                                grid[0][cell[0] + ix],
                                grid[1][cell[1] + iy],
                                grid[2][cell[2] + iz],
                            )
                        ]
                        weights[k, node] += (
                            basis[ix](local[0])
                            * basis[iy](local[1])
                            * basis[iz](local[2])
                        )
        return weights
    for k, point in enumerate(points):
        cell, local = [], []
        for a in range(3):
            g = grid[a]
            t = (point[a] - g[0]) / (g[-1] - g[0]) * (len(g) - 1)
            i = int(np.clip(np.floor(t), 0, len(g) - 2))
            cell.append(i)
            local.append(t - i)
        for corner in range(8):
            bits = [(corner >> a) & 1 for a in range(3)]
            node = index[tuple(grid[a][cell[a] + bits[a]] for a in range(3))]
            weights[k, node] += np.prod(
                [local[a] if bits[a] else 1 - local[a] for a in range(3)]
            )
    return weights


def _spline_weights(nodes: np.ndarray, points: np.ndarray) -> np.ndarray:
    """(P, N) Catmull-Rom weights of a trilinear flex's lattice nodes for points in its rest frame: per axis the four
    nodes around the point's cell (phantoms past the ends extrapolated linearly), as a tensor product. The drawn surface
    passes through the nodes and bends smoothly between them (C1), where _lattice_weights bends at every cell face."""
    grid = [np.unique(np.round(nodes[:, a], 9)) for a in range(3)]
    index = {tuple(np.round(n, 9)): i for i, n in enumerate(nodes)}

    def axis(g, x):
        n = len(g) - 1
        u = (x - g[0]) / (g[-1] - g[0]) * n
        i = int(np.clip(np.floor(u), 0, n - 1))
        t = u - i
        basis = (
            (-t + 2 * t * t - t**3) / 2,
            (2 - 5 * t * t + 3 * t**3) / 2,
            (t + 4 * t * t - 3 * t**3) / 2,
            (-t * t + t**3) / 2,
        )
        out = {}
        for j, w in zip(range(i - 1, i + 3), basis):
            if j < 0:  # phantom 2 P0 - P1
                pairs = ((0, 2 * w), (1, -w))
            elif j > n:  # phantom 2 Pn - Pn-1
                pairs = ((n, 2 * w), (n - 1, -w))
            else:
                pairs = ((j, w),)
            for jj, ww in pairs:
                out[jj] = out.get(jj, 0.0) + ww
        return out

    weights = np.zeros((len(points), len(nodes)))
    for k, point in enumerate(points):
        wx, wy, wz = (axis(grid[a], point[a]) for a in range(3))
        for ix, a in wx.items():
            for iy, b in wy.items():
                for iz, c in wz.items():
                    weights[k, index[(grid[0][ix], grid[1][iy], grid[2][iz])]] += (
                        a * b * c
                    )
    return weights


def _add_skin(
    spec,
    name: str,
    flex_xml: str,
    mesh_file,
    pos,
    quat,
    scale,
    texture,
    fit=None,
    smooth: bool = False,
) -> None:
    """Draw a trilinear flex with the object's visual mesh, deformed as the flex is.

    A MuJoCo skin whose bones are the flex's lattice nodes, each vertex weighted
    by the interpolation MuJoCo applies to the flex itself (the nodes only
    translate, so linear blend skinning is exactly that interpolation).
    ``fit`` (lo, hi): stretch the mesh's bounds to this box first.
    """
    probe = mujoco.MjModel.from_xml_string(flex_xml)
    probe_data = mujoco.MjData(probe)
    mujoco.mj_kinematics(probe, probe_data)
    bodies = probe.flex_nodebodyid[
        probe.flex_nodeadr[0] : probe.flex_nodeadr[0] + probe.flex_nodenum[0]
    ]
    nodes = probe_data.xpos[bodies].copy()
    vert, texcoord, faces = _read_obj(mesh_file)
    rotation = np.zeros(9)
    mujoco.mju_quat2Mat(rotation, quat / np.linalg.norm(quat))
    vert = (vert * scale) @ rotation.reshape(3, 3).T + pos
    if fit is not None:
        lo, hi = vert.min(0), vert.max(0)
        vert = fit[0] + (vert - lo) * (fit[1] - fit[0]) / np.maximum(hi - lo, 1e-9)
    if smooth and 'dof="quadratic"' not in flex_xml:
        weights = _spline_weights(nodes, vert)
    else:
        weights = _lattice_weights(nodes, vert, quadratic='dof="quadratic"' in flex_xml)
    material = None
    if texture:
        spec.add_texture(
            name=f"{name}/skin_texture",
            type=mujoco.mjtTexture.mjTEXTURE_2D,
            file=texture,
            colorspace=mujoco.mjtColorSpace.mjCOLORSPACE_SRGB,
        )
        material = spec.add_material(name=f"{name}/skin_material")
        material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = f"{name}/skin_texture"
    skin = spec.add_skin(name=f"{name}/skin")
    skin.vert = vert.ravel().tolist()
    skin.face = faces.ravel().tolist()
    if texcoord is not None:
        # MuJoCo stores textures top row first; OBJ's v runs bottom to top.
        skin.texcoord = (
            np.column_stack([texcoord[:, 0], 1 - texcoord[:, 1]]).ravel().tolist()
        )
    if material is not None:
        skin.material = material.name
    skin.bodyname = [f"{name}/{probe.body(b).name}" for b in bodies]
    skin.bindpos = nodes.ravel().tolist()
    skin.bindquat = np.tile([1.0, 0.0, 0.0, 0.0], len(bodies)).tolist()
    ids, values = [], []
    for b in range(len(bodies)):
        used = np.flatnonzero(np.abs(weights[:, b]) > 1e-9)
        ids.append(used.tolist())
        values.append(weights[used, b].tolist())
    skin.vertid = ids
    skin.vertweight = values


def bristle_pad_spec(component, material: Material, absolutize) -> mujoco.MjSpec:
    """The bundle object with its bristle collision replaced by a trilinear pad.

    The pad fills the oriented box ``object.json["bristles"]``; its top layer
    of nodes is pinned to the object, the rest bend and compress. It is a
    collision stand-in, drawn only with collision geometry (group 3): the
    cameras show the brush's own bristle mesh.
    """
    box = component.meta.get("bristles")
    if not box:
        raise ValueError(f"{component.id}: the bundle object has no 'bristles' box")
    p = material.params
    half = np.asarray(box["half_size"], dtype=float)
    gap = float(p["top_gap"])
    if not 0 <= gap < half[2]:
        raise ValueError(f"{material.ref}: top_gap must be within the bristle box")
    half[2] -= gap / 2  # the box's +z face is the head; the tips are at -z
    centre = np.asarray(box["pos"], dtype=float)
    quat = np.asarray(box["quat_wxyz"], dtype=float)
    w, x, y, z = quat / np.linalg.norm(quat)
    box_z = np.array(
        [2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)]
    )
    centre = centre - box_z * gap / 2
    cells = [int(c) for c in p["cellcount"]]
    count = [c + 1 for c in cells]
    spacing = 2 * half / np.maximum(np.asarray(cells), 1)
    top = count[2] - 1
    text = component.mjcf.read_text()
    pad = f"""<frame pos="{_fmt(centre)}" quat="{_fmt(quat)}">
<flexcomp name="bristles" type="grid" dim="3" count="{count[0]} {count[1]} {count[2]}"
  spacing="{_fmt(spacing)}" dof="trilinear" cellcount="{cells[0]} {cells[1]} {cells[2]}"
  mass="{float(p["mass"]):.9g}" radius="{float(p["radius"]):.9g}" rgba="0.08 0.08 0.08 1"
  group="{COLLISION_GROUP}">
  <pin gridrange="0 0 {top} {count[0] - 1} {count[1] - 1} {top}"/>
  <elasticity young="{float(p["young"]):.9g}" poisson="{float(p["poisson"]):.9g}"
    damping="{float(p["damping"]):.9g}"/>
  {_contact_xml(p, contype=PAD_BITS[0], conaffinity=PAD_BITS[1])}
</flexcomp></frame>"""
    text, n = re.subn(
        r'(<body name="object"[^>]*>)', r"\1" + pad.replace("\\", "\\\\"), text
    )
    if n != 1:
        raise ValueError(f'{component.id}: expected one <body name="object">')
    child = absolutize(mujoco.MjSpec.from_string(text), component.mjcf)
    for geom in list(child.geoms):
        if geom.name.startswith("bristles_"):
            child.delete(geom)
        elif geom.contype or geom.conaffinity:
            # The head's hull reaches into the pad: keep the two apart while
            # both still touch everything else (default bits 1/1).
            geom.contype, geom.conaffinity = HEAD_BITS
    if p["head_mass"] is not None:
        visual = [g for g in child.geoms if g.mass > 0]
        total = sum(g.mass for g in visual)
        for g in visual:
            g.mass = g.mass * float(p["head_mass"]) / total
    return child


def apply_rigid(child: mujoco.MjSpec, material: Material) -> None:
    """Contact and mass overrides of a ``rigid`` material on a bundle object."""
    p = material.params
    if p.get(
        "cup_wall"
    ):  # a thin-walled cup instead of the bundle's wall hulls (cup_wall.py)
        from raiden_sim.world.cup_wall import apply_cup_wall

        apply_cup_wall(child, p["cup_wall"], material.ref)
    for geom in child.geoms:
        if geom.contype or geom.conaffinity:
            geom.friction = p["friction"]
            geom.solref = p["solref"]
            geom.solimp = [*p["solimp"], 0.5, 2.0][:5]
            geom.condim = int(p["condim"])
            geom.priority = int(p["priority"])
    if p["mass"] is not None:
        visual = [g for g in child.geoms if g.mass > 0]
        total = sum(g.mass for g in visual)
        if not total:
            raise ValueError(
                f"{material.ref}: the object has no massive geoms to scale"
            )
        for g in visual:
            g.mass = g.mass * float(p["mass"]) / total


def add_granular(spec, obj, bundle, material: Material, absolutize) -> int:
    """``count[1]`` free grains cycling through the material's variants."""
    p = material.params
    variants = list(p["variants"])
    if not variants:
        raise ValueError(f"{material.ref}: a granular material needs variants")
    total = int(p["count"][1])
    components = [bundle.component("objects", v) for v in variants]
    for i in range(total):
        component = components[i % len(components)]
        child = absolutize(mujoco.MjSpec.from_file(str(component.mjcf)), component.mjcf)
        visual = [g for g in child.geoms if not (g.contype or g.conaffinity)]
        for geom in [g for g in child.geoms if g.contype or g.conaffinity]:
            child.delete(geom)
        if len(visual) != 1 or visual[0].type != mujoco.mjtGeom.mjGEOM_MESH:
            raise ValueError(f"{component.id}: expected one visual mesh per grain")
        root = child.body("object")
        mesh = visual[0].meshname
        if p["mass"] is not None:
            visual[0].mass = float(p["mass"])
        root.add_geom(
            name="grain",
            type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
            meshname=mesh,
            mass=0,
            contype=1,
            conaffinity=1,
            group=3,
            condim=int(p["condim"]),
            friction=p["friction"],
            solref=p["solref"],
            solimp=[*p["solimp"], 0.5, 2.0][:5],
            priority=int(p["priority"]),
            rgba=(0.8, 0.6, 0.4, 1),
        )
        park = PARK + np.array([(i % 10) * PARK_SPACING, (i // 10) * PARK_SPACING, 0])
        frame = spec.worldbody.add_frame(pos=park)
        body = frame.attach_body(root, prefix=f"{obj.name}/{i}/")
        body.name = f"{obj.name}/{i}"
        body.add_freejoint(name=f"{obj.name}/{i}/free")
    return total


def _flex_id(model, name: str) -> int:
    flex = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, name)
    if flex < 0:
        raise KeyError(f"No flex {name!r} in the model")
    return flex


def _free_qpos(model, body: int) -> int:
    joint = model.body_jntadr[body]
    if joint < 0 or model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
        return -1
    return int(model.jnt_qposadr[joint])


def _flex_nodes(model, data, flex: int):
    """Moving bodies of a flex (3 world-axis slides each) and their rest state."""
    if model.flex_interp[flex]:
        start, count = model.flex_nodeadr[flex], model.flex_nodenum[flex]
        bodies = model.flex_nodebodyid[start : start + count]
    else:
        start, count = model.flex_vertadr[flex], model.flex_vertnum[flex]
        bodies = model.flex_vertbodyid[start : start + count]
    qpos, axes, rest = [], [], []
    for body in dict.fromkeys(int(b) for b in bodies):
        if model.body_jntnum[body] != 3:
            continue  # pinned to its parent
        joints = range(model.body_jntadr[body], model.body_jntadr[body] + 3)
        if any(model.jnt_type[j] != mujoco.mjtJoint.mjJNT_SLIDE for j in joints):
            raise ValueError(f"Flex node body {model.body(body).name} is not 3 slides")
        frame = data.xmat[body].reshape(3, 3)
        qpos.append([model.jnt_qposadr[j] for j in joints])
        axes.append([frame @ model.jnt_axis[j] for j in joints])
        rest.append(data.xpos[body].copy())
    return (
        np.asarray(qpos, dtype=int).reshape(-1, 3),
        np.asarray(axes, dtype=float).reshape(-1, 3, 3),
        np.asarray(rest, dtype=float).reshape(-1, 3),
    )


def resolve_parts(model, task, materials) -> dict[str, Parts]:
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    parts: dict[str, Parts] = {}
    for obj in task.objects:
        material = materials.get(obj.name)
        if obj.kind == "deformable":
            flex = _flex_id(model, f"{obj.name}/{obj.name}")
            qpos, axes, rest = _flex_nodes(model, data, flex)
            parts[obj.name] = Parts(
                obj.name,
                obj.kind,
                flex=flex,
                node_qpos=qpos,
                node_axes=axes,
                node_rest=rest,
                material=material,
            )
        elif obj.kind == "granular":
            count = int(material.params["count"][1])
            bodies = np.array([model.body(f"{obj.name}/{i}").id for i in range(count)])
            parts[obj.name] = Parts(
                obj.name,
                obj.kind,
                grains=bodies,
                grain_qpos=np.array([_free_qpos(model, b) for b in bodies]),
                grain_geoms=np.array(
                    [model.geom(f"{obj.name}/{i}/grain").id for i in range(count)]
                ),
                material=material,
            )
        elif obj.kind == "field":
            parts[obj.name] = Parts(obj.name, obj.kind, material=material)
        else:
            body = model.body(obj.name).id
            flex = -1
            if material is not None and material.model == "bristle_pad":
                flex = _flex_id(model, f"{obj.name}/bristles")
            parts[obj.name] = Parts(
                obj.name,
                obj.kind,
                body=body,
                free_qpos=_free_qpos(model, body),
                flex=flex,
                material=material,
            )
    return parts


def object_points(model, data, parts: Parts) -> np.ndarray:
    """World points bounding an object's collision geometry (for resting it)."""
    points = []
    if parts.flex >= 0:
        start, count = model.flex_vertadr[parts.flex], model.flex_vertnum[parts.flex]
        points.append(data.flexvert_xpos[start : start + count])
    if parts.body >= 0:
        bodies = {parts.body} | {
            b for b in range(model.nbody) if _descends(model, b, parts.body)
        }
        for geom in np.flatnonzero(np.isin(model.geom_bodyid, list(bodies))):
            if not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
                continue
            points.append(geom_points(model, data, geom))
    return np.concatenate(points) if points else _EMPTY_F


def _descends(model, body: int, root: int) -> bool:
    while body > 0:
        if body == root:
            return True
        body = model.body_parentid[body]
    return False


def geom_points(model, data, geom: int) -> np.ndarray:
    R, x = data.geom_xmat[geom].reshape(3, 3), data.geom_xpos[geom]
    kind, size = model.geom_type[geom], model.geom_size[geom]
    if kind == mujoco.mjtGeom.mjGEOM_MESH:
        mesh = model.geom_dataid[geom]
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        local = model.mesh_vert[start : start + count].astype(float)
    elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
        local = np.array([[0, 0, -size[0]], [0, 0, size[0]]], dtype=float)
        return local + x  # orientation-free
    else:
        if kind == mujoco.mjtGeom.mjGEOM_BOX or kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
            h = size[:3]
        elif kind in (mujoco.mjtGeom.mjGEOM_CAPSULE,):
            h = np.array([size[0], size[0], size[1] + size[0]])
        elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
            h = np.array([size[0], size[0], size[1]])
        else:
            return x[None].copy()
        local = np.array(np.meshgrid(*[[-1, 1]] * 3)).reshape(3, -1).T * h
    return local @ R.T + x


def surface_height(component, absolutize) -> float:
    """Height of an object's top surface above its origin, at its centre."""
    child = absolutize(mujoco.MjSpec.from_file(str(component.mjcf)), component.mjcf)
    model = child.compile()
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    geomid = np.zeros(1, dtype=np.int32)
    hit = mujoco.mj_ray(
        model,
        data,
        np.array([0.0, 0.0, 2.0]),
        np.array([0.0, 0.0, -1.0]),
        np.array([0, 0, 0, 1, 0, 0], dtype=np.uint8),
        1,
        -1,
        geomid,
    )
    if hit < 0:
        raise ValueError(f"{component.id}: no collision surface at its centre")
    return 2.0 - hit


def mean_texture_rgb(component, absolutize, default=(0.5, 0.5, 0.5)) -> list[float]:
    """Typical colour (0-1, sRGB) of an object's base-colour texture: the median
    of its texels, ignoring black padding, for flat stand-ins of the object."""
    import cv2

    child = absolutize(mujoco.MjSpec.from_file(str(component.mjcf)), component.mjcf)
    for texture in child.textures:
        if (
            texture.file
            and texture.colorspace == mujoco.mjtColorSpace.mjCOLORSPACE_SRGB
        ):
            image = cv2.imread(texture.file, cv2.IMREAD_COLOR)
            if image is not None:
                texels = image.reshape(-1, 3)
                texels = texels[texels.max(1) > 16]
                if len(texels):
                    return [float(v) / 255 for v in np.median(texels, 0)[::-1]]
    return list(default)


def field_decal(spec, obj, material: Material, support_body, extent, height: float):
    """A visual plane on the support carrying the field's texture."""
    p = material.params
    cells = np.ceil(np.asarray(extent) / float(p["cell"])).astype(int)
    texture = spec.add_texture(
        name=f"{obj.name}/texture",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        width=int(cells[0]),
        height=int(cells[1]),
        nchannel=4,
        colorspace=mujoco.mjtColorSpace.mjCOLORSPACE_SRGB,
    )
    texture.data = bytes(int(cells[0]) * int(cells[1]) * 4)
    material_ = spec.add_material(name=f"{obj.name}/material")
    material_.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = f"{obj.name}/texture"
    support_body.add_geom(
        name=f"{obj.name}/decal",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[extent[0] / 2, extent[1] / 2, 0.0002],
        pos=[0, 0, height + 0.0006],
        material=f"{obj.name}/material",
        contype=0,
        conaffinity=0,
        mass=0,
        density=0,
        group=2,
    )
    return tuple(int(c) for c in cells)
