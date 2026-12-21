"""Blender worker: build the station scene once, then render requested states.

Runs in its own Python with ``bpy`` (``raiden-sim blender-setup``), because
Blender pins an older NumPy than the simulator. It imports nothing from
raiden_sim: the parent process exports geometry as glTF and sends poses.

This file is the only code that uses Blender's Python API. Blender is GPL;
check how that applies before distributing raiden-sim outside TRI.

Started as ``python -I worker.py scene.json``. The scene file lists the
geoms (glTF meshes, Y-up, or field decals), the deformables (skins and
visible flexes: faces, texture coordinates and texture), the fields' texture
sizes, cameras, lights and Cycles settings. Requests are one JSON object per
line on stdin; replies are one JSON line each on the original stdout.
Blender's own console output goes to stderr.

``{"cmd": "render", "geoms": [[16 floats] ...], "cameras": {name: [16]},
"output": dir}`` sets every geom's world matrix (row-major, same order as the
scene file), poses each camera (MuJoCo's camera frame equals Blender's: -Z
forward, +Y up) and writes ``<dir>/<camera>.png``. With ``"deformables":
file`` it first sets their vertices (float32 world coordinates, all
deformables in scene-file order); with ``"textures": {field: file}`` the
fields' textures (H x W x 4 uint8, rows from -y to +y of the support).
``{"cmd": "quit"}`` exits.

With ``"layers": true`` in the scene file, renders are for compositing over a
captured room: the film is transparent, the PNG is 16-bit RGBA, and each
camera also gets ``<dir>/<camera>_depth.f32`` (float32 H x W, top row first;
metres along the camera axis, 1e10 where nothing was hit). ``"floor_z"`` then
adds a floor at that height that only catches shadows.
"""

import json
import os
import sys
import time

import numpy as np


def _reply(stream, value) -> None:
    stream.write(json.dumps(value) + "\n")
    stream.flush()


def _configure_device(bpy, scene, requested: str) -> str:
    """Pick a GPU backend when allowed; report the device actually used."""
    scene.cycles.device = "CPU"
    if requested == "cpu":
        return "CPU"
    preferences = bpy.context.preferences.addons["cycles"].preferences
    for backend in ("OPTIX", "CUDA", "METAL", "HIP", "ONEAPI"):
        try:
            preferences.compute_device_type = backend
        except TypeError:
            continue
        preferences.get_devices()
        gpus = [d for d in preferences.devices if d.type == backend]
        if gpus:
            for device in preferences.devices:
                device.use = device.type == backend
            scene.cycles.device = "GPU"
            return f"GPU:{backend}:" + ",".join(d.name for d in gpus)
    if requested == "gpu":
        raise RuntimeError(
            "No Cycles GPU device is available (--sim-blender-device gpu)"
        )
    return "CPU"


def _camera(bpy, spec):
    """A pinhole camera matching OpenCV intrinsics (pixel centres at integers)."""
    width, height = spec["width"], spec["height"]
    (fx, _, cx), (_, fy, cy), _ = spec["K"]
    if abs(fx - fy) > 1e-6 * fx:
        raise ValueError(
            f"{spec['name']}: Blender cameras need square pixels (fx == fy)"
        )
    data = bpy.data.cameras.new(spec["name"])
    data.sensor_fit, data.sensor_width = "HORIZONTAL", 36.0
    data.lens = fx * 36.0 / width
    # Blender shifts are fractions of the image width, measured from the
    # frame centre at (W - 1) / 2, (H - 1) / 2 in OpenCV pixel coordinates.
    data.shift_x = ((width - 1) / 2 - cx) / width
    data.shift_y = (cy - (height - 1) / 2) / width
    data.clip_start, data.clip_end = 0.005, 50.0
    obj = bpy.data.objects.new(spec["name"], data)
    obj.rotation_mode = "QUATERNION"
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _import_mesh(bpy, path: str):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path, merge_vertices=False)
    created = [o for o in bpy.data.objects if o not in before]
    meshes = [o for o in created if o.type == "MESH"]
    if len(meshes) != 1:
        raise RuntimeError(f"{path}: expected one mesh, got {len(meshes)}")
    mesh = meshes[0]
    mesh.parent = None
    for obj in created:
        if obj is not mesh:
            bpy.data.objects.remove(obj, do_unlink=True)
    for collection in list(mesh.users_collection):
        collection.objects.unlink(mesh)
    return mesh


def _material(bpy, name: str, spec, image=None):
    """Dielectric PBR like the glTF meshes; a texture replaces the base colour."""
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    nodes, links = material.node_tree.nodes, material.node_tree.links
    shader = nodes["Principled BSDF"]
    shader.inputs["Base Color"].default_value = spec["rgba"]
    shader.inputs["Alpha"].default_value = spec["rgba"][3]
    shader.inputs["Roughness"].default_value = spec["roughness"]
    shader.inputs["Metallic"].default_value = spec["metallic"]
    if image is not None:
        texture = nodes.new("ShaderNodeTexImage")
        texture.name = "texture"
        texture.image = image
        texture.extension = "EXTEND"
        links.new(texture.outputs["Color"], shader.inputs["Base Color"])
        links.new(texture.outputs["Alpha"], shader.inputs["Alpha"])
    return material


class _Field:
    """A surface field's texture, shown by its decals.

    Cycles' persistent render data keeps the pixels it first loaded for an
    image, whatever is written to it later, so each update is a new image
    that the decals switch to.
    """

    def __init__(self, bpy, name: str, spec, path: str):
        self.bpy, self.name = bpy, name
        self.size = (spec["width"], spec["height"])
        self.nodes = []
        self.image = self._image(path)

    def _image(self, path: str):
        rgba = np.fromfile(path, dtype=np.uint8)
        if rgba.size != self.size[0] * self.size[1] * 4:
            raise ValueError(f"{self.name}: texture {path} has {rgba.size} bytes")
        image = self.bpy.data.images.new(self.name, *self.size, alpha=True)
        image.colorspace_settings.name = "sRGB"
        # Blender's rows start at the bottom (v = 0), the field's at -y.
        image.pixels.foreach_set(rgba.astype(np.float32) / 255.0)
        image.update()
        return image

    def decal(self, spec):
        """The top face of a decal box, the texture's rows along +y."""
        bpy = self.bpy
        x, y, z = spec["size"]
        mesh = bpy.data.meshes.new(spec["name"])
        mesh.from_pydata(
            [(-x, -y, z), (x, -y, z), (x, y, z), (-x, y, z)], [], [(0, 1, 2, 3)]
        )
        mesh.uv_layers.new(name="UVMap").data.foreach_set(
            "uv", [0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0]
        )
        material = _material(bpy, spec["name"], spec, self.image)
        self.nodes.append(material.node_tree.nodes["texture"])
        mesh.materials.append(material)
        return bpy.data.objects.new(spec["name"], mesh)

    def update(self, path: str) -> None:
        old, self.image = self.image, self._image(path)
        for node in self.nodes:
            node.image = self.image
        self.bpy.data.images.remove(old)


def _deformable(bpy, spec, root: str):
    """A mesh whose vertices each request sets: a skin or a visible flex."""
    arrays = np.load(os.path.join(root, spec["arrays"]))
    mesh = bpy.data.meshes.new(spec["name"])
    mesh.from_pydata(arrays["vertices"].tolist(), [], arrays["faces"].tolist())
    image = None
    if "uv" in arrays:
        loops = np.empty(len(mesh.loops), dtype=np.int32)
        mesh.loops.foreach_get("vertex_index", loops)
        layer = mesh.uv_layers.new(name="UVMap")
        layer.data.foreach_set("uv", arrays["uv"][loops].ravel())
        image = bpy.data.images.load(os.path.join(root, spec["texture"]))
    if spec.get("smooth", True):
        mesh.shade_smooth()  # MuJoCo draws skins with per-vertex normals
    else:  # a rigid part bent for the cameras: smooth across small angles, sharp at its edges
        mesh.shade_smooth()
        try:
            mesh.set_sharp_from_angle(angle=0.6)
        except AttributeError:
            mesh.shade_flat()
    mesh.materials.append(_material(bpy, spec["name"], spec, image))
    obj = bpy.data.objects.new(spec["name"], mesh)
    if spec.get("thickness"):  # a shell flex: its mid-surface, solidified to both sides
        solid = obj.modifiers.new("thickness", "SOLIDIFY")
        solid.thickness, solid.offset, solid.use_even_offset = (
            float(spec["thickness"]),
            0.0,
            True,
        )
    bpy.context.scene.collection.objects.link(obj)
    return mesh


def _layers(bpy, scene, floor_z):
    """Transparent film, 16-bit RGBA and a depth pass; returns the depth output node."""
    scene.render.film_transparent = True
    scene.render.dither_intensity = 0.0
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "16"
    scene.view_layers[0].use_pass_z = True
    scene.use_nodes = True
    nodes, links = scene.node_tree.nodes, scene.node_tree.links
    nodes.clear()
    layer = nodes.new("CompositorNodeRLayers")
    composite = nodes.new("CompositorNodeComposite")
    links.new(layer.outputs["Image"], composite.inputs["Image"])
    depth = nodes.new("CompositorNodeOutputFile")
    depth.format.file_format = "OPEN_EXR"
    depth.format.color_depth = "32"
    depth.format.color_mode = "BW"
    links.new(layer.outputs["Depth"], depth.inputs[0])
    if floor_z is not None:
        corners = [(-10, -10), (10, -10), (10, 10), (-10, 10)]
        mesh = bpy.data.meshes.new("shadow_floor")
        mesh.from_pydata([(x, y, floor_z) for x, y in corners], [], [(0, 1, 2, 3)])
        # A shadow catcher still bounces light onto the station; keep it dark.
        dark = {"rgba": [0.16, 0.16, 0.17, 1.0], "roughness": 0.9, "metallic": 0.0}
        mesh.materials.append(_material(bpy, "shadow_floor", dark))
        floor = bpy.data.objects.new("shadow_floor", mesh)
        floor.is_shadow_catcher = True
        scene.collection.objects.link(floor)
    return depth


def _save_depth(bpy, exr: str, path: str) -> None:
    """Blender's depth EXR as raw float32, so the parent needs no EXR reader."""
    image = bpy.data.images.load(exr)
    image.colorspace_settings.is_data = True
    width, height = image.size
    pixels = np.empty(width * height * 4, np.float32)
    image.pixels.foreach_get(pixels)
    bpy.data.images.remove(image)
    os.remove(exr)
    # Blender's rows run bottom to top.
    pixels.reshape(height, width, 4)[::-1, :, 0].tofile(path)


def main() -> None:
    protocol = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)  # Blender prints render progress to stdout
    import bpy
    from mathutils import Matrix, Vector

    job = json.loads(open(sys.argv[1]).read())
    root = os.path.dirname(os.path.abspath(sys.argv[1]))
    started = time.perf_counter()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    render = scene.render
    engine = job.get("engine", "CYCLES")
    if engine.startswith("BLENDER_EEVEE"):
        # EEVEE Next, with options from the profile's "eevee"; Cycles is the default.
        names = {e.identifier for e in render.bl_rna.properties["engine"].enum_items}
        render.engine = (
            engine
            if engine in names
            else next(n for n in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE") if n in names)
        )
        for key, value in job.get("eevee", {}).items():
            if hasattr(scene.eevee, key):
                setattr(scene.eevee, key, value)
            else:
                print(
                    f"[blender worker] this Blender's EEVEE has no {key!r}; ignored",
                    file=sys.stderr,
                )
    else:
        render.engine = "CYCLES"
    cycles = job["cycles"]
    scene.cycles.samples = int(cycles["samples"])
    scene.cycles.max_bounces = int(cycles["max_bounces"])
    for key in ("diffuse_bounces", "glossy_bounces", "transmission_bounces"):
        setattr(scene.cycles, key, int(cycles[key]))
    scene.cycles.sample_clamp_indirect = float(cycles["sample_clamp_indirect"])
    scene.cycles.blur_glossy = float(cycles["blur_glossy"])
    scene.cycles.use_denoising = bool(cycles.get("use_denoising", True))
    scene.cycles.denoiser = cycles["denoiser"]
    if (
        "denoising_use_gpu" in cycles
    ):  # OIDN on the GPU (Blender 4.1+); the CPU default costs ~0.5 s per HD frame
        scene.cycles.denoising_use_gpu = bool(cycles["denoising_use_gpu"])
    render.use_persistent_data = True
    if cycles.get(
        "threads"
    ):  # CPU threads for scene sync and the CPU side of rendering; default: every core
        render.threads_mode, render.threads = "FIXED", int(cycles["threads"])
    if cycles.get(
        "bvh"
    ):  # Cycles' debug_bvh_type; DYNAMIC_BVH measured no faster than the default (4.5.3)
        scene.cycles.debug_bvh_type = cycles["bvh"]
    if cycles.get("adaptive_threshold"):
        scene.cycles.use_adaptive_sampling = True
        scene.cycles.adaptive_threshold = float(cycles["adaptive_threshold"])
    render.use_motion_blur = False
    render.resolution_percentage = 100
    render.image_settings.file_format = "PNG"
    render.image_settings.color_mode = "RGB"
    render.image_settings.color_depth = "8"
    render.image_settings.compression = 0  # frames are read back at once: skip zlib
    film = job["film"]
    scene.view_settings.view_transform = film["view_transform"]
    scene.view_settings.look = film["look"]
    scene.view_settings.exposure = float(film["exposure"])
    device = _configure_device(bpy, scene, job["device"])
    depth = _layers(bpy, scene, job.get("floor_z")) if job.get("layers") else None

    lighting = job["lighting"]
    world = bpy.data.worlds.new("Station")
    world.use_nodes = True
    background = world.node_tree.nodes["Background"]
    background.inputs["Color"].default_value = lighting["world_color"]
    background.inputs["Strength"].default_value = lighting["world_strength"]
    scene.world = world
    target = Vector(lighting["target"])
    for entry in lighting["lights"]:
        light = bpy.data.lights.new(entry["name"], "AREA")
        # "shape" RECTANGLE (with "size_y", e.g. a linear LED troffer) or DISK (the default); a per-light "color"
        light.energy, light.shape, light.size = (
            entry["energy"],
            entry.get("shape", "DISK"),
            entry["size"],
        )
        if light.shape in ("RECTANGLE", "ELLIPSE"):
            light.size_y = entry.get("size_y", entry["size"])
        light.color = entry.get("color", lighting["light_color"])
        obj = bpy.data.objects.new(entry["name"], light)
        scene.collection.objects.link(obj)
        obj.location = Vector(entry["position"])
        aim = (
            Vector(entry["direction"])
            if "direction" in entry
            else (target - obj.location)
        )
        if (
            "long_axis" in entry
        ):  # the light's local y (its size_y side) along this direction, square to the aim
            z = -aim.normalized()
            y = Vector(entry["long_axis"])
            y = (y - y.dot(z) * z).normalized()
            obj.rotation_euler = Matrix((y.cross(z), y, z)).transposed().to_euler()
        else:
            obj.rotation_euler = aim.to_track_quat("-Z", "Y").to_euler()

    fields = {
        name: _Field(bpy, name, spec, os.path.join(root, spec["texture"]))
        for name, spec in job.get("fields", {}).items()
    }
    templates, objects = {}, []
    for geom in job["geoms"]:
        if "decal" in geom:
            obj = fields[geom["decal"]].decal(geom)
        else:
            path = os.path.join(root, geom["mesh"])
            if path in templates:
                obj = templates[path].copy()  # shares mesh and material data
            else:
                obj = templates[path] = _import_mesh(bpy, path)
        obj.name = geom["name"]
        obj.rotation_mode = "QUATERNION"
        scene.collection.objects.link(obj)
        objects.append(obj)
    if job.get("cycles", {}).get("instance_meshes", True):
        # Cycles bakes the transform of a mesh with one user into its BVH, so every moved part is rebuilt each frame
        # (most of a frame's time). A second user of each moving mesh, far below the scene, keeps them instanced:
        # moving a part then only updates the top-level BVH. Same pixels, 3x faster per camera (A100, 448x252).
        for obj in list(objects):
            if obj.type == "MESH" and obj.data.users == 1:
                twin = obj.copy()
                twin.name = obj.name + ".instance_keeper"
                scene.collection.objects.link(twin)
                twin.location = (0.0, 0.0, -1000.0)
    deformables = [_deformable(bpy, spec, root) for spec in job.get("deformables", [])]
    ends = np.cumsum([3 * spec["vertices"] for spec in job.get("deformables", [])])

    cameras = {}
    for spec in job["cameras"]:
        cameras[spec["name"]] = {
            "object": _camera(bpy, spec),
            "size": (spec["width"], spec["height"]),
            "hidden": [objects[i] for i in spec["hidden_geoms"]],
        }
    _reply(
        protocol,
        {
            "ready": True,
            "blender": bpy.app.version_string,
            "device": device,
            "geoms": len(objects),
            "deformables": len(deformables),
            "fields": len(fields),
            "setup_s": time.perf_counter() - started,
        },
    )

    phases = None
    if os.environ.get(
        "RAIDEN_BLENDER_STATS"
    ):  # profiling: wall time per Cycles status phase, in each reply
        import collections

        phases, last = collections.Counter(), [None, 0.0]

        def on_stats(text):
            now = time.perf_counter()
            if last[0] is not None:
                phases[last[0]] += 1e3 * (now - last[1])
            status = text.split("|")[-1].strip()
            last[0] = (
                "Sample" if status.startswith("Sample") else status.split(" (")[0][:40]
            )
            last[1] = now

        bpy.app.handlers.render_stats.append(on_stats)

    for line in sys.stdin:
        request = json.loads(line)
        if phases is not None:
            phases.clear()
        if request.get("cmd") == "quit":
            break
        try:
            started = time.perf_counter()
            for obj, matrix in zip(objects, request["geoms"], strict=True):
                obj.matrix_world = Matrix(
                    [matrix[0:4], matrix[4:8], matrix[8:12], matrix[12:16]]
                )
            for name, matrix in request["cameras"].items():
                camera = cameras[name]
                camera["object"].matrix_world = Matrix(
                    [matrix[0:4], matrix[4:8], matrix[8:12], matrix[12:16]]
                )
            if "deformables" in request:
                vertices = np.fromfile(request["deformables"], dtype=np.float32)
                if vertices.size != (ends[-1] if len(ends) else 0):
                    raise ValueError(f"{vertices.size // 3} deformable vertices sent")
                for mesh, part in zip(deformables, np.split(vertices, ends[:-1])):
                    mesh.vertices.foreach_set("co", part)
                    mesh.update()
            for name, path in request.get("textures", {}).items():
                fields[name].update(path)
            files, camera_ms = {}, {}
            setup_ms = 1e3 * (time.perf_counter() - started)
            for name in request["cameras"]:
                camera = cameras[name]
                scene.camera = camera["object"]
                if tuple(camera["size"]) != (render.resolution_x, render.resolution_y):
                    render.resolution_x, render.resolution_y = camera["size"]
                for obj in camera["hidden"]:
                    obj.hide_render = True
                path = os.path.join(request["output"], f"{name}.png")
                render.filepath = path
                if depth is not None:
                    depth.base_path = request["output"]
                    depth.file_slots[0].path = f"{name}_depth_"
                camera_started = time.perf_counter()
                bpy.ops.render.render(write_still=True)
                for obj in camera["hidden"]:
                    obj.hide_render = False
                if depth is not None:
                    # Blender appends the frame number to file output names.
                    exr = f"{name}_depth_{scene.frame_current:04d}.exr"
                    _save_depth(
                        bpy,
                        os.path.join(request["output"], exr),
                        os.path.join(request["output"], f"{name}_depth.f32"),
                    )
                files[name] = path
                camera_ms[name] = 1e3 * (time.perf_counter() - camera_started)
            _reply(
                protocol,
                {
                    "ok": True,
                    "files": files,
                    "ms": 1e3 * (time.perf_counter() - started),
                    "update_ms": setup_ms,
                    "camera_ms": camera_ms,
                    **(
                        {
                            "phase_ms": {
                                k: round(v, 1) for k, v in phases.most_common(12)
                            }
                        }
                        if phases is not None
                        else {}
                    ),
                },
            )
        except Exception as error:  # noqa: BLE001 - reported to the parent
            _reply(protocol, {"ok": False, "error": f"{type(error).__name__}: {error}"})


if __name__ == "__main__":
    main()
