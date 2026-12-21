"""Browser meshes: the viewer must shade like the sim branch's viewer."""

import json
import struct
import unittest

import mujoco
import numpy as np

from raiden_sim.taskspec import load_task
from raiden_sim.world.core import build_world
from raiden_sim.world.layout import sample_layout

from ._common import bundle, need_bundle

try:
    import trimesh  # noqa: F401

    from raiden_sim.render import gltf
except ImportError:  # the viewer extra is not installed
    gltf = None


def read_glb(data: bytes):
    """The JSON document and one accessor reader of a GLB file."""
    length = struct.unpack("<I", data[12:16])[0]
    document = json.loads(data[20 : 20 + length])
    binary = data[20 + length + 8 :]

    def accessor(index):
        entry = document["accessors"][index]
        view = document["bufferViews"][entry["bufferView"]]
        start = view.get("byteOffset", 0) + entry.get("byteOffset", 0)
        width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[entry["type"]]
        dtype = {5126: np.float32, 5125: np.uint32}[entry["componentType"]]
        count = entry["count"] * width
        values = np.frombuffer(binary, dtype=dtype, count=count, offset=start)
        return values.reshape(-1, width)

    return document, accessor


@need_bundle
@unittest.skipIf(gltf is None, "viewer extra not installed")
class ViewerMeshTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        task = load_task("hang_mugs")
        station = bundle().component("stations", task.station).meta
        cls.world = build_world(
            task, bundle(), sample_layout(task.layout, station, 0, bundle=bundle())
        )
        robot = bundle().component("robots", cls.world.provenance["robot"]["id"])
        cls.appearance = json.loads((robot.root / "appearance.json").read_text())[
            "materials"
        ]

    def exports(self):
        model = self.world.model
        for geom in range(model.ngeom):
            if (
                not gltf.visible(model, geom)
                or model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH
            ):
                continue
            _, rgba, finish = gltf.geom_style(model, geom, self.appearance)
            yield geom, read_glb(gltf.mesh_glb(model, geom, rgba, *finish))

    def test_meshes_have_normals_and_dielectric_materials(self):
        model = self.world.model
        robot = 0
        for geom, (document, _) in self.exports():
            name = model.geom(geom).name
            primitive = document["meshes"][0]["primitives"][0]
            self.assertIn("NORMAL", primitive["attributes"], name)
            pbr = document["materials"][0]["pbrMetallicRoughness"]
            if "baseColorTexture" in pbr:
                self.assertEqual(pbr["baseColorFactor"][:3], [1.0, 1.0, 1.0], name)
                if "metallicRoughnessTexture" not in pbr:
                    self.assertEqual(pbr["metallicFactor"], 0.0, name)
                continue
            material = model.geom_matid[geom]
            prefix, _, short = model.material(material).name.rpartition("/")
            if prefix in ("left", "right"):
                # The station palette's linear values, not 8-bit rounded ones.
                expected = self.appearance[short]
                self.assertEqual(pbr["baseColorFactor"], expected["rgba"], name)
                self.assertEqual(pbr["roughnessFactor"], expected["roughness"], name)
                # Dielectric unless the palette says otherwise (the screws).
                self.assertEqual(
                    pbr["metallicFactor"], expected.get("metallic", 0.0), name
                )
                robot += 1
            else:
                self.assertEqual(pbr["metallicFactor"], 0.0, name)
        self.assertGreater(robot, 10)

    def test_texture_coordinates_match_mujocos(self):
        """glTF and MuJoCo 3.3.5 both put V = 0 at the top of the image."""
        from scipy.spatial import cKDTree

        model = self.world.model
        checked = 0
        for geom, (document, accessor) in self.exports():
            attributes = document["meshes"][0]["primitives"][0]["attributes"]
            if "TEXCOORD_0" not in attributes:
                continue
            mesh = model.geom_dataid[geom]
            fa, fn = model.mesh_faceadr[mesh], model.mesh_facenum[mesh]
            ta = model.mesh_texcoordadr[mesh]
            used = np.unique(model.mesh_facetexcoord[fa : fa + fn])
            expected = cKDTree(model.mesh_texcoord[ta + used])
            exported = accessor(attributes["TEXCOORD_0"])
            # A V flip would move almost every coordinate, not just a few.
            distance, _ = expected.query(exported)
            self.assertLess(float(distance.max()), 1e-5, model.geom(geom).name)
            checked += 1
        self.assertGreater(checked, 4)


if __name__ == "__main__":
    unittest.main()
