"""A passive 3D browser view of the simulated station (viser).

Shows the scene as physics runs, plus buttons to reset the objects and to
show what each camera sees (the 3D view from a camera's pose, and each camera's rendered images, live, in the
panel). Flexes (cloth, bread) are meshes updated with their vertices; surface fields (spills) are images lying on their support. It has no control role of its own: arms are
driven by whatever Raiden command is running, exactly as on a physical station. ``rd teleop --sim --control viser``
adds its gizmos to this view (``SimBackend.viser_server``).
"""

from __future__ import annotations

import threading
import time
from typing import TYPE_CHECKING

import mujoco
import numpy as np

from raiden_sim.render.gltf import (
    VISIBLE_GROUPS,
    geom_style,
    load_appearance,
    mesh_glb,
    primitive_mesh,
    visible,
)

if TYPE_CHECKING:
    from raiden_sim.backend import SimBackend


#: Camera feeds in the panel: width (px) and refresh rate.
FEED_WIDTH = 400
FEED_HZ = 5.0


class Viewer:
    def __init__(
        self,
        backend: "SimBackend",
        host: str,
        port: int,
        server=None,
        feeds: bool = True,
    ):
        """``server``: draw into this viser server (a station's, which outlives
        the viewer) instead of starting one. ``feeds``: the panel's small live
        camera images (a station shows its cameras in a floating window instead)."""
        import viser

        self.backend = backend
        self.model = backend.world.model
        self.data = mujoco.MjData(self.model)
        self._own_server = server is None
        self.server = server or viser.ViserServer(
            host=host, port=port, label="raiden-sim"
        )
        self.server.scene.set_up_direction("+z")
        self.url = f"http://{host}:{port}"
        appearance = load_appearance(backend.bundle, backend.robot)
        self._frames = {}
        glbs = {}  # both arms and repeated objects share one export
        moving = set()
        for geom in range(self.model.ngeom):
            if not visible(self.model, geom):
                continue
            body = int(self.model.geom_bodyid[geom])
            if body not in self._frames:
                self._frames[body] = self.server.scene.add_frame(
                    f"/b{body}", show_axes=False
                )
            name = f"/b{body}/g{geom}"
            pos, quat = self.model.geom_pos[geom], self.model.geom_quat[geom]
            if self.model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
                key, rgba, finish = geom_style(self.model, geom, appearance)
                if key not in glbs:
                    glbs[key] = mesh_glb(self.model, geom, rgba, *finish)
                self.server.scene.add_glb(name, glbs[key], position=pos, wxyz=quat)
            else:
                mesh, flat = primitive_mesh(self.model, geom)
                if mesh is None:
                    continue
                # Primitives take MuJoCo's rgba as their display colour.
                rgba = self.model.geom_rgba[geom]
                self.server.scene.add_mesh_simple(
                    name,
                    mesh.vertices,
                    mesh.faces,
                    color=tuple(int(round(v * 255)) for v in rgba[:3]),
                    opacity=float(rgba[3]),
                    flat_shading=flat,
                    position=pos,
                    wxyz=quat,
                )
            if self.model.body_weldid[body] != 0 or self.model.body_mocapid[body] >= 0:
                moving.add(body)
        self._moving = sorted(moving)
        self._static_done = False
        self._flexes = []
        for flex in range(self.model.nflex):
            if self.model.flex_group[flex] not in VISIBLE_GROUPS:
                continue  # a collision stand-in (a brush's bristle pad)
            start, count = self.model.flex_vertadr[flex], self.model.flex_vertnum[flex]
            if self.model.flex_dim[flex] == 2:
                adr, num = (
                    self.model.flex_elemdataadr[flex],
                    self.model.flex_elemnum[flex],
                )
                faces = self.model.flex_elem[adr : adr + 3 * num].reshape(-1, 3)
            else:
                adr, num = (
                    self.model.flex_shelldataadr[flex],
                    self.model.flex_shellnum[flex],
                )
                faces = self.model.flex_shell[adr : adr + 3 * num].reshape(-1, 3)
            colour = tuple(int(round(v * 255)) for v in self.model.flex_rgba[flex][:3])
            self._flexes.append(
                (flex, slice(start, start + count), faces.copy(), colour)
            )
        self._skins = [
            skin_mesh(self.model, skin)
            for skin in range(self.model.nskin)
            if self.model.skin_group[skin] in VISIBLE_GROUPS
        ]
        self._field_versions: dict[str, int] = {}
        with self.server.gui.add_folder("Simulation"):
            self.status = self.server.gui.add_markdown(self._status())
            reset = self.server.gui.add_button("Reset objects (next layout)")
            reset.on_click(lambda _: self._reset())
            self.view = self.server.gui.add_dropdown(
                "View", ["Orbit", *backend.world.cameras]
            )
            self.view.on_update(lambda _: self._apply_view())
        # What each camera records, live, small (the right wrist turned upright, as policies and the converter show it).
        self._feeds = {}
        if feeds:
            with self.server.gui.add_folder("Cameras"):
                for name in backend.world.cameras:
                    show = self.server.gui.add_checkbox(
                        name.replace("_camera", "").replace("_", " "),
                        name != "ego_camera",
                    )
                    image = self.server.gui.add_image(
                        np.zeros((FEED_WIDTH * 9 // 16, FEED_WIDTH, 3), np.uint8),
                        format="jpeg",
                        jpeg_quality=80,
                        visible=show.value,
                    )
                    show.on_update(
                        lambda _, i=image, c=show: setattr(i, "visible", c.value)
                    )
                    self._feeds[name] = (show, image)
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run, name="sim-viewer", daemon=True
        )
        self._thread.start()
        self._feed_thread = threading.Thread(
            target=self._run_feeds, name="sim-viewer-feeds", daemon=True
        )
        self._feed_thread.start()

    def _run_feeds(self) -> None:
        """Refresh the shown camera images at FEED_HZ from the renderer's latest frames."""
        import cv2

        seqs: dict[str, int] = {}
        while not self._stop.wait(1 / FEED_HZ):
            for name, (show, image) in self._feeds.items():
                if not show.value:
                    continue
                frame = self.backend.renderer.wait_frame(
                    name, seqs.get(name, 0), timeout=0
                )
                if frame is None:
                    continue
                seqs[name] = frame.seq
                h, w = frame.color_bgr.shape[:2]
                small = cv2.resize(
                    frame.color_bgr,
                    (FEED_WIDTH, FEED_WIDTH * h // w),
                    interpolation=cv2.INTER_AREA,
                )
                rgb = small[:, :, ::-1]
                if name == "right_wrist_camera":
                    rgb = rgb[::-1, ::-1]
                image.image = np.ascontiguousarray(rgb)

    def _status(self) -> str:
        b = self.backend
        return (
            f"**{b.task.name}** · layout seed {b._layout_seed}\n\n"
            f"Assets {b.bundle.version} · camera render {b.renderer.render_ms:.0f} ms"
        )

    def _reset(self) -> None:
        self.backend.reset_objects(self.backend._layout_seed + 1)

    def _apply_view(self) -> None:
        name = self.view.value
        if name == "Orbit":
            return
        spec = self.backend.world.cameras[name]
        for client in self.server.get_clients().values():
            cam = self.data.cam_xpos[self.model.camera(name).id]
            mat = self.data.cam_xmat[self.model.camera(name).id].reshape(3, 3)
            client.camera.position = cam
            client.camera.look_at = cam - mat[:, 2] * 0.5
            client.camera.up_direction = mat[:, 1]
            client.camera.fov = 2 * np.arctan(spec.height / 2 / spec.K[1, 1])

    def _run(self) -> None:
        seq = 0
        while not self._stop.is_set():
            snap = self.backend.physics.snapshot(newer_than=seq, timeout=0.5)
            if snap is None or snap.seq == seq:
                continue
            seq = snap.seq
            self.data.qpos[:] = snap.qpos
            self.data.mocap_pos[:] = snap.mocap_pos
            self.data.mocap_quat[:] = snap.mocap_quat
            mujoco.mj_kinematics(self.model, self.data)
            if self.model.nflex:
                mujoco.mj_flex(self.model, self.data)
            mujoco.mj_camlight(self.model, self.data)
            bodies = self._moving if self._static_done else list(self._frames)
            with self.server.atomic():
                for body in bodies:
                    frame = self._frames.get(body)
                    if frame is not None:
                        frame.position = self.data.xpos[body]
                        frame.wxyz = self.data.xquat[body]
                for flex, vertices, faces, colour in self._flexes:
                    self.server.scene.add_mesh_simple(
                        f"/flex{flex}",
                        self.data.flexvert_xpos[vertices].copy(),
                        faces,
                        color=colour,
                        side="double",
                    )
                for skin in self._skins:
                    self.server.scene.add_mesh_simple(
                        f"/skin{skin.index}",
                        skin.vertices(self.data),
                        skin.faces,
                        color=skin.colour,
                    )
                self._show_fields()
            self._static_done = True
            if self.view.value != "Orbit":
                self._apply_view()
            self.status.content = self._status()
            time.sleep(1 / 30)

    def _show_fields(self) -> None:
        for name, state in getattr(self.backend, "fields", {}).items():
            if self._field_versions.get(name) == state.version:
                continue
            self._field_versions[name] = state.version
            body = state.support.body
            R = self.data.xmat[body].reshape(3, 3)
            position = self.data.xpos[body] + R @ np.array([0, 0, state.height + 0.001])
            # viser images lie in their frame's x-y plane, image up along +y.
            self.server.scene.add_image(
                f"/field/{name}",
                state.overlay()[::-1],
                float(state.extent[0]),
                float(state.extent[1]),
                format="png",
                position=position,
                wxyz=self.data.xquat[body],
                cast_shadow=False,
            )

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2)
        self._feed_thread.join(timeout=2)
        if self._own_server:
            self.server.stop()


def start_viewer(
    backend: "SimBackend", host: str = "127.0.0.1", port: int = 8090
) -> Viewer:
    viewer = Viewer(backend, host, port)
    print(f"[sim] viewer at {viewer.url}", flush=True)
    return viewer


class _Skin:
    """A MuJoCo skin's vertices by linear blend skinning, as MuJoCo's renderers draw it."""

    def __init__(self, model, index):
        self.index = index
        v0, nv = model.skin_vertadr[index], model.skin_vertnum[index]
        f0, nf = model.skin_faceadr[index], model.skin_facenum[index]
        b0, nb = model.skin_boneadr[index], model.skin_bonenum[index]
        self.rest = model.skin_vert[v0 : v0 + nv].astype(float)
        self.faces = model.skin_face[f0 : f0 + nf].copy()
        self.bodies = model.skin_bonebodyid[b0 : b0 + nb].copy()
        self.bindpos = model.skin_bonebindpos[b0 : b0 + nb].astype(float)
        bind = np.zeros((nb, 9))
        for b in range(nb):
            mujoco.mju_quat2Mat(bind[b], model.skin_bonebindquat[b0 + b].astype(float))
        self.bind = bind.reshape(nb, 3, 3)
        self.weights = np.zeros((nv, nb))
        for b in range(nb):
            a, n = model.skin_bonevertadr[b0 + b], model.skin_bonevertnum[b0 + b]
            self.weights[model.skin_bonevertid[a : a + n], b] = (
                model.skin_bonevertweight[a : a + n]
            )
        self.weights /= np.maximum(self.weights.sum(1, keepdims=True), 1e-12)
        # A vertex has a few bones (at most eight on a flex lattice): keep only
        # those (vertex, bone) pairs, with the vertex in the bone's bind frame.
        self._vert, self._bone = np.nonzero(self.weights)
        self._weight = self.weights[self._vert, self._bone][:, None]
        self._local = np.einsum(
            "pji,pj->pi",
            self.bind[self._bone],
            self.rest[self._vert] - self.bindpos[self._bone],
        )
        self.colour = _skin_colour(model, index)

    def vertices(self, data) -> np.ndarray:
        R = data.xmat[self.bodies].reshape(-1, 3, 3)[self._bone]
        world = (
            np.einsum("pij,pj->pi", R, self._local) + data.xpos[self.bodies][self._bone]
        )
        weighted = self._weight * world
        n = len(self.rest)
        return np.column_stack(
            [np.bincount(self._vert, weighted[:, i], minlength=n) for i in range(3)]
        ).astype(np.float32)


def skin_mesh(model, index) -> _Skin:
    return _Skin(model, index)


def _skin_colour(model, index):
    """Median colour of the skin material's base-colour texture (else its rgba)."""
    material = model.skin_matid[index]
    rgba = model.skin_rgba[index]
    if material >= 0:
        tex = model.mat_texid[material, mujoco.mjtTextureRole.mjTEXROLE_RGB]
        if tex >= 0:
            adr, n = model.tex_adr[tex], model.tex_nchannel[tex]
            size = model.tex_width[tex] * model.tex_height[tex]
            texels = model.tex_data[adr : adr + size * n].reshape(-1, n)[:, :3]
            texels = texels[texels.max(1) > 16]
            if len(texels):
                return tuple(int(v) for v in np.median(texels, 0))
        rgba = model.mat_rgba[material]
    return tuple(int(round(v * 255)) for v in rgba[:3])
