"""Visible MuJoCo geoms as glTF.

Shared by the browser viewer and the Blender renderer so both show the same
materials: dielectric PBR with linear colour, a white base under colour
textures, the normal and packed occlusion/roughness/metallic maps, and
MuJoCo's own per-corner normals and texcoords.
"""

from __future__ import annotations

import json

import mujoco
import numpy as np

VISIBLE_GROUPS = {0, 1, 2}
# glTF is Y-up. Blender's importer turns Y-up into Z-up, so meshes meant for
# Blender are written rotated the other way: (x, y, z) -> (x, z, -y).
Z_UP_TO_Y_UP = np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])


def visible(model: mujoco.MjModel, geom: int) -> bool:
    """Exported geoms; a field's decal is drawn from the field itself instead."""
    return (
        model.geom_group[geom] in VISIBLE_GROUPS
        and model.geom_rgba[geom, 3] > 0
        and model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_PLANE
        and not model.geom(geom).name.endswith("/decal")
    )


def load_appearance(bundle, robot: str) -> dict:
    """The robot's linear material palette (appearance.json), or none."""
    try:
        root = bundle.component("robots", robot).root
        return json.loads((root / "appearance.json").read_text()).get("materials", {})
    except (FileNotFoundError, KeyError):
        return {}


def geom_style(model: mujoco.MjModel, geom: int, appearance: dict):
    """Linear colour and finish of a mesh geom, plus a cache key.

    Station and object colours come from their source assets and are already
    linear. Robot materials use the station palette in appearance.json, since
    MuJoCo's copies are display-space values.
    """
    material = model.geom_matid[geom]
    rgba = model.mat_rgba[material] if material >= 0 else model.geom_rgba[geom]
    roughness, metallic = 0.5, 0.0
    if material >= 0:
        prefix, _, name = model.material(material).name.rpartition("/")
        finish = appearance.get(name) if prefix in ("left", "right") else None
        if finish is not None:
            rgba = finish["rgba"]
            roughness = finish.get("roughness", roughness)
            metallic = finish.get("metallic", metallic)
    rgba = [float(v) for v in rgba]
    key = (
        int(model.geom_dataid[geom]),
        int(material),
        tuple(rgba),
        roughness,
        metallic,
    )
    return key, rgba, (roughness, metallic)


def texture(model, material, role):
    """One material texture role as a PIL image, bytes exactly as in the PNG."""
    tex = model.mat_texid[material, role] if material >= 0 else -1
    if tex < 0:
        return None
    from PIL import Image

    h, w, c = model.tex_height[tex], model.tex_width[tex], model.tex_nchannel[tex]
    adr = model.tex_adr[tex]
    data = model.tex_data[adr : adr + h * w * c].reshape(h, w, c)
    return Image.fromarray(np.ascontiguousarray(data[..., :3]))


def mesh_glb(model, geom, rgba, roughness, metallic, *, y_up: bool = False) -> bytes:
    """A mesh geom as GLB.

    Every corner keeps MuJoCo's own normal (the render meshes carry 30 degree
    crease normals) and texcoord. Materials are dielectric with linear
    colour: a white base under colour textures, plus the normal and packed
    occlusion/roughness/metallic maps. Without an explicit material glTF
    defaults to fully metallic, which renders dark under viser's lighting.
    """
    import trimesh
    from trimesh.visual.material import PBRMaterial
    from trimesh.visual.texture import TextureVisuals, unmerge_faces

    mesh = model.geom_dataid[geom]
    va, vn = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
    fa, fn = model.mesh_faceadr[mesh], model.mesh_facenum[mesh]
    na, nn = model.mesh_normaladr[mesh], model.mesh_normalnum[mesh]
    vertices = model.mesh_vert[va : va + vn]
    normals = model.mesh_normal[na : na + nn]
    indices = [model.mesh_facenormal[fa : fa + fn]]
    uv = None
    if model.mesh_texcoordnum[mesh]:
        ta, tn = model.mesh_texcoordadr[mesh], model.mesh_texcoordnum[mesh]
        # MuJoCo 3.3.5 stores V from the image top, as glTF does; trimesh
        # expects OBJ's bottom origin and flips V again on export.
        uv = model.mesh_texcoord[ta : ta + tn].copy()
        uv[:, 1] = 1.0 - uv[:, 1]
        indices.append(model.mesh_facetexcoord[fa : fa + fn])
    faces, vertex_ids, normal_ids, *uv_ids = unmerge_faces(
        model.mesh_face[fa : fa + fn], *indices
    )

    roles = mujoco.mjtTextureRole
    material = model.geom_matid[geom]
    color = texture(model, material, roles.mjTEXROLE_RGB) if uv is not None else None
    orm = texture(model, material, roles.mjTEXROLE_ORM) if color is not None else None
    factor = (
        [1.0, 1.0, 1.0, float(rgba[3])] if color is not None else list(map(float, rgba))
    )
    pbr = PBRMaterial(
        name="surface",
        baseColorFactor=factor,
        baseColorTexture=color,
        normalTexture=texture(model, material, roles.mjTEXROLE_NORMAL)
        if color is not None
        else None,
        metallicRoughnessTexture=orm,
        occlusionTexture=orm,
        # Packed maps carry their own values; factors only scale them.
        roughnessFactor=1.0 if orm is not None else roughness,
        metallicFactor=1.0 if orm is not None else metallic,
        alphaMode="BLEND" if factor[3] < 1 else "OPAQUE",
    )
    corner_vertices, corner_normals = vertices[vertex_ids], normals[normal_ids]
    if y_up:
        corner_vertices = corner_vertices @ Z_UP_TO_Y_UP.T
        corner_normals = corner_normals @ Z_UP_TO_Y_UP.T
    result = trimesh.Trimesh(
        vertices=corner_vertices,
        faces=faces,
        vertex_normals=corner_normals,
        visual=TextureVisuals(
            uv=uv[uv_ids[0]] if uv is not None else None, material=pbr
        ),
        process=False,
    )

    def exact_factor(document):
        # trimesh stores factors in 8 bits; the dark robot greys need more.
        for entry in document["materials"]:
            entry["pbrMetallicRoughness"]["baseColorFactor"] = factor

    return trimesh.Scene(result).export(
        file_type="glb", include_normals=True, tree_postprocessor=exact_factor
    )


def primitive_mesh(model, geom):
    import trimesh

    kind, size = model.geom_type[geom], model.geom_size[geom]
    if kind == mujoco.mjtGeom.mjGEOM_BOX:
        return trimesh.creation.box(extents=2 * size), True
    if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
        return trimesh.creation.icosphere(subdivisions=2, radius=size[0]), False
    if kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
        return trimesh.creation.cylinder(radius=size[0], height=2 * size[1]), False
    if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
        return trimesh.creation.capsule(radius=size[0], height=2 * size[1]), False
    if kind == mujoco.mjtGeom.mjGEOM_PLANE:  # size 0 is infinite in MuJoCo
        x, y = (float(s) if s > 0 else 50.0 for s in size[:2])
        corners = [[-x, -y, 0], [x, -y, 0], [x, y, 0], [-x, y, 0]]
        return trimesh.Trimesh(corners, [[0, 1, 2], [0, 2, 3]], process=False), True
    return None, False


def srgb_to_linear(value):
    value = np.clip(np.asarray(value, dtype=float), 0.0, 1.0)
    return np.where(value <= 0.04045, value / 12.92, ((value + 0.055) / 1.055) ** 2.4)


def primitive_glb(model, geom, *, y_up: bool = False) -> bytes | None:
    """A primitive geom as GLB; MuJoCo's rgba is a display colour, as in the viewer."""
    import trimesh
    from trimesh.visual.material import PBRMaterial
    from trimesh.visual.texture import TextureVisuals

    mesh, flat = primitive_mesh(model, geom)
    if mesh is None:
        return None
    if flat:
        mesh = trimesh.graph.smooth_shade(mesh, angle=np.radians(30))
    rgba = model.geom_rgba[geom]
    factor = [*map(float, srgb_to_linear(rgba[:3])), float(rgba[3])]
    vertices, normals = mesh.vertices, mesh.vertex_normals
    if y_up:
        vertices, normals = vertices @ Z_UP_TO_Y_UP.T, normals @ Z_UP_TO_Y_UP.T
    result = trimesh.Trimesh(
        vertices=vertices, faces=mesh.faces, vertex_normals=normals, process=False
    )
    result.visual = TextureVisuals(
        material=PBRMaterial(
            name="surface",
            baseColorFactor=factor,
            metallicFactor=0.0,
            roughnessFactor=0.5,
            alphaMode="BLEND" if factor[3] < 1 else "OPAQUE",
        )
    )

    def exact_factor(document):
        for entry in document["materials"]:
            entry["pbrMetallicRoughness"]["baseColorFactor"] = factor

    return trimesh.Scene(result).export(
        file_type="glb", include_normals=True, tree_postprocessor=exact_factor
    )
