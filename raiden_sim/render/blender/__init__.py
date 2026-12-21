"""Blender (Cycles) rendering of the simulated cameras.

:class:`BlenderRenderer` exports the visible scene once as glTF, with the same
materials as the browser viewer, starts :mod:`raiden_sim.render.blender.worker` in
Blender's own Python, and renders camera images for given physics states. The
camera rig, intrinsics and mounts are the simulated station's; lights, film
and Cycles settings come from the station's ``render.json`` in the asset
bundle, so they are versioned with the assets.

It draws what the MuJoCo and Filament cameras draw. Skins (the bread, tea
bag and towel visual meshes) and visible flexes are meshes whose vertices are
sent with every state, skinned as in the viewer; a surface field's decal is a
quad on top of its box carrying the field's texture
(:meth:`BlenderRenderer.set_texture`); planes are drawn too.

Blender takes seconds per frame set: ``raiden-sim policy`` renders in lockstep
with the physics, and recordings can be re-rendered afterwards from their saved
states (``raiden-sim rerender``).
"""

from __future__ import annotations

import json
import os
import select
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import cv2
import mujoco
import numpy as np

from raiden_sim.live.viewer import skin_mesh
from raiden_sim.render.gltf import (
    VISIBLE_GROUPS,
    geom_style,
    load_appearance,
    mesh_glb,
    primitive_glb,
    srgb_to_linear,
    texture,
    visible,
)

DEFAULT_ENV = Path.home() / ".cache" / "raiden-sim" / "blender-venv"
WORKER = Path(__file__).with_name("worker.py")
BPY_VERSION = "4.5.3"
BPY_REQUIREMENTS = (f"bpy=={BPY_VERSION}", "numpy==1.26.4", "pillow>=11,<13")


def _die_with_parent() -> None:
    """In the Blender child, before exec: on Linux, have the kernel kill it when its parent dies, so a killed
    renderer never leaves Cycles running on a GPU (orphaned workers piled up and wedged a DGX's driver)."""
    if sys.platform.startswith("linux"):
        import ctypes
        import signal

        ctypes.CDLL("libc.so.6", use_errno=True).prctl(
            1, signal.SIGKILL
        )  # PR_SET_PDEATHSIG


def default_python() -> Path:
    return DEFAULT_ENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def setup_environment(path: Path = DEFAULT_ENV) -> Path:
    """Create the Blender Python environment (uv, Python 3.11, bpy)."""
    uv = shutil.which("uv")
    if uv is None:
        raise RuntimeError(
            "Install uv (https://docs.astral.sh/uv/) to create the Blender environment"
        )
    path = Path(path).expanduser()
    subprocess.run([uv, "venv", "--python", "3.11", str(path)], check=True)
    python = path / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    subprocess.run(
        [uv, "pip", "install", "--python", str(python), *BPY_REQUIREMENTS], check=True
    )
    subprocess.run(
        [str(python), "-I", "-c", "import bpy; print('bpy', bpy.app.version_string)"],
        check=True,
    )
    return python


def load_profile(bundle, station: str) -> dict[str, Any]:
    root = bundle.component("stations", station).root
    path = root / "render.json"
    if not path.exists():
        raise FileNotFoundError(
            f"The asset bundle's station {station!r} has no render.json; Blender "
            "rendering needs assets v0.3.0 or newer"
        )
    return json.loads(path.read_text())


def _field_of(model: mujoco.MjModel, geom: int) -> str | None:
    """The surface field whose decal ``geom`` is (``objects.field_decal``), if any."""
    name = model.geom(geom).name
    if not name.endswith("/decal") or model.geom_group[geom] not in VISIBLE_GROUPS:
        return None
    field = name.removesuffix("/decal")
    if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXTURE, f"{field}/texture") < 0:
        return None
    return field


def _texture_file(field: str) -> str:
    return f"textures/{field.replace('/', '_')}.rgba"


def _drawn(model: mujoco.MjModel, geom: int) -> bool:
    """The viewer's geoms plus planes, which the viewer leaves to its own grid."""
    if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_PLANE:
        return model.geom_group[geom] in VISIBLE_GROUPS and model.geom_rgba[geom, 3] > 0
    return visible(model, geom)


def _finish(model: mujoco.MjModel, material: int) -> dict[str, float]:
    """A material's PBR roughness and metallic where set, else the meshes' default."""
    roughness, metallic = 0.5, 0.0
    if material >= 0:
        if model.mat_roughness[material] >= 0:
            roughness = float(model.mat_roughness[material])
        if model.mat_metallic[material] >= 0:
            metallic = float(model.mat_metallic[material])
    return {"roughness": roughness, "metallic": metallic}


class BlenderRenderer:
    """One persistent Blender process rendering a fixed camera rig.

    ``layers=True`` renders for compositing the station over a captured room
    (a Gaussian splat): the background is transparent and :meth:`render_layers`
    returns colour with alpha and depth. ``floor_z`` adds a floor at that height
    that only catches shadows, so the station's shadows fall on the room's floor.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        cameras: Mapping[str, Any],
        *,
        bundle=None,
        robot: str | None = None,
        station: str | None = None,
        left_base_body: int = 0,
        profile: dict | None = None,
        appearance: dict | None = None,
        python: str | os.PathLike | None = None,
        samples: int | None = None,
        device: str = "auto",
        workdir: str | os.PathLike | None = None,
        timeout_s: float = 300.0,
        layers: bool = False,
        floor_z: float | None = None,
        finray=None,
    ):
        if device not in ("auto", "gpu", "cpu"):
            raise ValueError("Blender device must be auto, gpu or cpu")
        if floor_z is not None and not layers:
            raise ValueError("floor_z needs layers=True")
        self.layers = layers
        self.model = model
        self.cameras = dict(cameras)
        self.timeout_s = timeout_s
        python = Path(python or default_python()).expanduser()
        if not python.exists():
            raise FileNotFoundError(
                f"No Blender Python at {python}; run `raiden-sim blender-setup` "
                "or pass --sim-blender-python"
            )
        self._own_dir = workdir is None
        self.workdir = Path(workdir or tempfile.mkdtemp(prefix="raiden-sim-blender-"))
        self.workdir.mkdir(parents=True, exist_ok=True)
        # Normally both come from the asset bundle; tests may pass them directly.
        profile = profile if profile is not None else load_profile(bundle, station)
        if appearance is None:
            appearance = load_appearance(bundle, robot) if bundle is not None else {}
        self.profile = profile
        self.finray = finray  # finray_visual.FinrayVisual: the Fin Ray fingers drawn as meshes that give way
        self._appearance = appearance
        self.fields: dict[str, tuple[int, int]] = {}  # name -> texture (width, height)
        self.geoms = self._export(appearance)
        self.deformables = self._export_deformables()
        job = {
            "geoms": [entry for _, entry in self.geoms],
            "deformables": [entry for _, entry in self.deformables],
            "fields": {
                name: {"width": w, "height": h, "texture": _texture_file(name)}
                for name, (w, h) in self.fields.items()
            },
            "cameras": [
                self._camera_job(name, spec) for name, spec in self.cameras.items()
            ],
            "lighting": self._lighting(profile["lighting"], left_base_body),
            "film": profile["film"],
            "cycles": {
                **profile["cycles"],
                **({"samples": samples} if samples else {}),
            },
            "engine": profile.get("engine", "CYCLES"),
            "eevee": profile.get("eevee", {}),
            "device": device,
            "layers": layers,
            "floor_z": floor_z,
        }
        (self.workdir / "scene.json").write_text(json.dumps(job, indent=1))
        self._log = open(self.workdir / "blender.log", "w")
        self._process = subprocess.Popen(
            [str(python), "-I", str(WORKER), str(self.workdir / "scene.json")],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._log,
            text=True,
            bufsize=1,
            preexec_fn=_die_with_parent,
        )
        self.info = self._read(timeout=self.timeout_s)
        if not self.info.get("ready"):
            raise RuntimeError(f"Blender worker failed to start: {self.info}")
        self._frame_dir = self.workdir / "frames"
        self._frame_dir.mkdir(exist_ok=True)
        self._geom_ids = np.array([g for g, _ in self.geoms], dtype=int)
        self._textures: dict[str, np.ndarray] = {}  # set, not yet sent
        self.render_ms = 0.0

    # -- scene export ---------------------------------------------------------------
    def _export(self, appearance: dict) -> list[tuple[int, dict]]:
        model, meshes = self.model, self.workdir / "meshes"
        meshes.mkdir(exist_ok=True)
        (self.workdir / "textures").mkdir(exist_ok=True)
        files: dict[Any, str] = {}
        geoms = []
        for geom in range(model.ngeom):
            name = model.geom(geom).name or f"geom_{geom}"
            field = _field_of(model, geom)
            if field is not None:
                geoms.append((geom, self._export_decal(geom, field)))
                continue
            if not _drawn(model, geom):
                continue
            if self.finray is not None and geom in self.finray.geoms:
                continue  # drawn as a deformable (_export_deformables)
            if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
                key, rgba, finish = geom_style(model, geom, appearance)
                if key not in files:
                    path = f"meshes/{len(files):04d}.glb"
                    (self.workdir / path).write_bytes(
                        mesh_glb(model, geom, rgba, *finish, y_up=True)
                    )
                    files[key] = path
            else:
                key = ("primitive", geom)
                data = primitive_glb(model, geom, y_up=True)
                if data is None:
                    continue
                path = f"meshes/{len(files):04d}.glb"
                (self.workdir / path).write_bytes(data)
                files[key] = path
            geoms.append((geom, {"name": name, "mesh": files[key]}))
        return geoms

    def _export_decal(self, geom: int, field: str) -> dict[str, Any]:
        """A field's decal: the top face of its box, textured with the field."""
        model = self.model
        tex = model.texture(f"{field}/texture").id
        width, height = int(model.tex_width[tex]), int(model.tex_height[tex])
        adr, size = model.tex_adr[tex], width * height * 4
        # The model's texture until the field sends one; MuJoCo stores it top
        # row first, fields send rows from -y to +y of their support.
        initial = model.tex_data[adr : adr + size].reshape(height, width, 4)[::-1]
        np.ascontiguousarray(initial).tofile(self.workdir / _texture_file(field))
        self.fields[field] = (width, height)
        return {
            "name": model.geom(geom).name,
            "decal": field,
            "size": model.geom_size[geom].tolist(),
            "rgba": [1.0, 1.0, 1.0, 1.0],
            **_finish(model, int(model.geom_matid[geom])),
        }

    def _export_deformables(self) -> list[tuple[Any, dict]]:
        """Skins and visible flexes: meshes whose vertices change with the state.

        Each entry is (vertices of a state in world coordinates, worker entry);
        the vertices go with every render request.
        """
        model, out = self.model, []
        for index in range(model.nskin):
            if model.skin_group[index] not in VISIBLE_GROUPS:
                continue
            skin = skin_mesh(model, index)
            material = int(model.skin_matid[index])
            image = texture(model, material, mujoco.mjtTextureRole.mjTEXROLE_RGB)
            uv = None
            if image is not None and model.skin_texcoordadr[index] >= 0:
                adr, n = model.skin_texcoordadr[index], model.skin_vertnum[index]
                uv = model.skin_texcoord[adr : adr + n].copy()
                uv[:, 1] = 1.0 - uv[:, 1]  # MuJoCo's v runs from the image top
            rgba = model.mat_rgba[material] if material >= 0 else model.skin_rgba[index]
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SKIN, index)
            entry = self._deformable_entry(
                len(out), name, skin.rest, skin.faces, uv, image, rgba,
                _finish(model, material),
            )  # fmt: skip
            out.append((skin.vertices, entry))
        for flex in range(model.nflex):
            if model.flex_group[flex] not in VISIBLE_GROUPS:
                continue  # collision only: drawn by its skin, or not at all
            start, count = model.flex_vertadr[flex], model.flex_vertnum[flex]
            if model.flex_dim[flex] == 2:
                adr, num = model.flex_elemdataadr[flex], model.flex_elemnum[flex]
                faces = model.flex_elem[adr : adr + 3 * num].reshape(-1, 3)
            else:
                adr, num = model.flex_shelldataadr[flex], model.flex_shellnum[flex]
                faces = model.flex_shell[adr : adr + 3 * num].reshape(-1, 3)
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_FLEX, flex)
            entry = self._deformable_entry(
                len(out), name, np.zeros((count, 3)), faces, None, None,
                model.flex_rgba[flex], _finish(model, -1),
            )  # fmt: skip
            if model.flex_dim[flex] == 2:
                # a shell (cloth) is its mid-surface: drawn as thick as it collides
                entry["thickness"] = 2.0 * float(model.flex_radius[flex])
            vertices = slice(start, start + count)
            out.append((lambda data, v=vertices: data.flexvert_xpos[v], entry))
        for geom in self.finray.geom_ids if self.finray is not None else ():
            gm = self.finray.geoms[geom]
            _, rgba, (roughness, metallic) = geom_style(
                model, geom, self._appearance or {}
            )
            entry = self._deformable_entry(
                len(out), model.geom(geom).name, gm.rest, gm.faces, None, None, rgba,
                {"roughness": roughness, "metallic": metallic},
            )  # fmt: skip
            entry["rgba"] = [
                float(v) for v in rgba
            ]  # geom_style's colours are linear already
            entry["smooth"] = False  # a printed part: sharp ribs, not a skin
            out.append((lambda data, g=geom: self.finray.vertices(data, g), entry))
        return out

    def _deformable_entry(self, index, name, vertices, faces, uv, image, rgba, finish):
        stem = f"meshes/deformable_{index:04d}"
        arrays = {
            "vertices": np.asarray(vertices, np.float32),
            "faces": np.asarray(faces, np.int32),
        }
        entry = {
            "name": name or stem,
            "arrays": f"{stem}.npz",
            "vertices": len(vertices),
            # A white base under colour textures, as for meshes; flat colours
            # are display colours, as for primitives and the viewer's flexes.
            "rgba": [*map(float, srgb_to_linear(rgba[:3])), float(rgba[3])],
            **finish,
        }
        if uv is not None:
            arrays["uv"] = np.asarray(uv, np.float32)
            image.save(self.workdir / f"{stem}.png")
            entry.update(texture=f"{stem}.png", rgba=[1.0, 1.0, 1.0, float(rgba[3])])
        np.savez(self.workdir / f"{stem}.npz", **arrays)
        return entry

    def _camera_job(self, name: str, spec) -> dict[str, Any]:
        hidden = {self.model.geom(g).id for g in spec.hide_geoms}
        return {
            "name": name,
            "width": int(spec.width),
            "height": int(spec.height),
            "K": np.asarray(spec.K, dtype=float).tolist(),
            "hidden_geoms": [i for i, (g, _) in enumerate(self.geoms) if g in hidden],
        }

    def _lighting(self, lighting: dict, left_base_body: int) -> dict[str, Any]:
        """Lights are authored in the left arm base frame; place them in the world."""
        if lighting.get("frame") != "left_arm_base":
            raise ValueError("render.json lighting must be in the left_arm_base frame")
        data = mujoco.MjData(self.model)
        mujoco.mj_kinematics(self.model, data)
        T = np.eye(4)
        T[:3, :3] = data.xmat[left_base_body].reshape(3, 3)
        T[:3, 3] = data.xpos[left_base_body]

        def world(p):
            return (T @ np.r_[np.asarray(p, dtype=float), 1.0])[:3].tolist()

        def rotate(
            v,
        ):  # a direction (a light's "direction" / "long_axis") into the world
            return (T[:3, :3] @ np.asarray(v, dtype=float)).tolist()

        lights = []
        for light in lighting["lights"]:
            entry = {**light, "position": world(light["position"])}
            for key in ("direction", "long_axis"):
                if key in light:
                    entry[key] = rotate(light[key])
            lights.append(entry)
        return {
            "world_color": lighting["world_color"],
            "world_strength": lighting["world_strength"],
            "light_color": lighting["light_color"],
            "target": world(lighting["target"]),
            "lights": lights,
        }

    # -- rendering --------------------------------------------------------------------
    def _read(self, timeout: float) -> dict:
        deadline = time.monotonic() + timeout
        stream = self._process.stdout
        while True:
            if self._process.poll() is not None:
                raise RuntimeError(
                    f"Blender worker exited ({self._process.returncode}); see {self.workdir / 'blender.log'}"
                )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"Blender worker did not answer in {timeout:.0f} s")
            ready, _, _ = select.select([stream], [], [], min(remaining, 1.0))
            if ready:
                line = stream.readline()
                if line:
                    return json.loads(line)

    def set_texture(self, name: str, rgba: np.ndarray) -> None:
        """Replace field ``name``'s texture (H x W x 4, rows from -y to +y of its support).

        Sent with the next :meth:`render`, like Filament's ``set_texture``.
        """
        if name not in self.fields:
            raise KeyError(f"No surface field {name!r} in the Blender scene")
        width, height = self.fields[name]
        if rgba.shape != (height, width, 4) or rgba.dtype != np.uint8:
            raise ValueError(
                f"{name}: texture must be {height} x {width} x 4 uint8, got "
                f"{rgba.shape} {rgba.dtype}"
            )
        self._textures[name] = rgba

    def render(self, data: mujoco.MjData, names=None) -> dict[str, np.ndarray]:
        """Render cameras for a state whose kinematics and cameras are computed.

        Call ``mj_kinematics``, ``mj_flex`` (if the model has flexes) and
        ``mj_camlight`` on ``data`` first. Returns BGR uint8 images, like the
        MuJoCo renderer's frames.
        """
        files = self._render(data, names)["files"]
        images = {}
        for name, path in files.items():
            image = cv2.imread(path, cv2.IMREAD_COLOR)
            if image is None:
                raise RuntimeError(f"Blender wrote no image for {name}")
            images[name] = image
        return images

    def render_layers(
        self, data: mujoco.MjData, names=None
    ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Colour and depth per camera, for a renderer made with ``layers=True``.

        Prepare ``data`` as for :meth:`render`. Colour is H x W x 4 uint16 BGRA
        with straight alpha, through the same view transform as :meth:`render`.
        Depth is H x W float32 metres along the camera axis, like MuJoCo's
        depth, and 1e10 where nothing was hit.
        """
        if not self.layers:
            raise ValueError("This renderer was made without layers=True")
        layers = {}
        for name, path in self._render(data, names)["files"].items():
            spec = self.cameras[name]
            color = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            depth = np.fromfile(path.removesuffix(".png") + "_depth.f32", np.float32)
            layers[name] = color, depth.reshape(spec.height, spec.width)
        return layers

    def _render(self, data: mujoco.MjData, names) -> dict[str, Any]:
        names = list(names or self.cameras)
        if self.finray is not None:
            self.finray.prepare(
                data
            )  # the fingers at the reading's closure, their faces round what they hold
        try:
            request = self._request(data, names)
        finally:
            if self.finray is not None:
                self.finray.restore(data)
        return self._send(request)

    def _request(self, data: mujoco.MjData, names) -> dict[str, Any]:
        geoms = np.zeros((len(self._geom_ids), 4, 4))
        geoms[:, 3, 3] = 1.0
        geoms[:, :3, :3] = data.geom_xmat[self._geom_ids].reshape(-1, 3, 3)
        geoms[:, :3, 3] = data.geom_xpos[self._geom_ids]
        cameras = {}
        for name in names:
            cam = self.model.camera(name).id
            T = np.eye(4)
            T[:3, :3] = data.cam_xmat[cam].reshape(3, 3)
            T[:3, 3] = data.cam_xpos[cam]
            cameras[name] = T.reshape(-1).tolist()
        request = {
            "cmd": "render",
            "geoms": geoms.reshape(len(geoms), 16).tolist(),
            "cameras": cameras,
            "output": str(self._frame_dir),
        }
        if self.deformables:
            # Vertices travel as one float32 file: thousands per skin.
            path = self._frame_dir / "deformables.f32"
            np.concatenate([vertices(data) for vertices, _ in self.deformables]).astype(
                np.float32
            ).tofile(path)
            request["deformables"] = str(path)
        if self._textures:
            request["textures"] = {}
            for name, rgba in self._textures.items():
                path = self._frame_dir / Path(_texture_file(name)).name
                np.ascontiguousarray(rgba).tofile(path)
                request["textures"][name] = str(path)
        return request

    def _send(self, request: dict[str, Any]) -> dict[str, Any]:
        self._process.stdin.write(json.dumps(request) + "\n")
        self._process.stdin.flush()
        reply = self._read(timeout=self.timeout_s)
        if not reply.get("ok"):
            raise RuntimeError(f"Blender render failed: {reply.get('error')}")
        self._textures.clear()
        self.render_ms = float(reply["ms"])
        self.last_timing = {
            k: reply[k] for k in ("update_ms", "camera_ms", "phase_ms") if k in reply
        }
        return reply

    def close(self) -> None:
        process = getattr(self, "_process", None)
        if process is not None and process.poll() is None:
            try:
                process.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                process.stdin.flush()
                process.wait(timeout=10)
            except (BrokenPipeError, subprocess.TimeoutExpired, OSError):
                process.kill()
        if process is not None:
            for stream in (process.stdin, process.stdout):
                try:
                    stream.close()
                except OSError:
                    pass
        if getattr(self, "_log", None) is not None:
            self._log.close()
        if self._own_dir:
            shutil.rmtree(self.workdir, ignore_errors=True)

    def __enter__(self) -> "BlenderRenderer":
        return self

    def __exit__(self, *args) -> None:
        self.close()


if sys.platform == "win32":  # select() on pipes is POSIX-only
    raise ImportError("Blender rendering needs macOS or Linux")
