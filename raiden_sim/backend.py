"""``rd --sim``: a simulated YAM station as Raiden's hardware backend.

Raiden calls :func:`create_backend` with the ``--sim-*`` options before any
station module loads. The backend builds the task's world, starts realtime
physics and the camera renderer, writes the sim station's configuration, and
then hands out simulated followers and cameras. Leader arms are real: a
station with leaders connected can drive the simulation through them.

Options (``--sim-<name> value``):

==================  =====================================================
task                Sim task to load (``raiden-sim tasks``); default hang_mugs
robot               Robot in the bundle; default the task's (yam_pro_finray)
seed                Layout seed; each new episode uses the next seed (0)
assets              Local asset bundle directory (default: pinned Hub bundle)
camera_size         Render size ``WxH`` for every camera (1280x720)
fps                 Camera rate (30)
depth               Also render and record depth (off)
shadows             ``auto`` (default: on unless it slows the cameras), true, false
viewer              Serve a 3D browser view (on); ``--sim-viewer false``
viewer_host/port    Viewer address (127.0.0.1, 8090)
config_dir          Sim station configuration (~/.config/raiden/sim)
reset               ``episode`` (default): reset the scene whenever the
                    station initializes its followers; ``never``
renderer            Camera renderer: ``mujoco`` (default, real time),
                    ``filament`` (physically based; real time on a GPU) or
                    ``blender`` (Cycles; seconds per frame set)
filament_device     ``auto`` (default), ``gpu`` or ``cpu`` (Mesa's lavapipe)
blender_python      Python with bpy for ``renderer blender`` (default:
                    ``raiden-sim blender-setup``'s environment)
blender_samples     Cycles samples per pixel (16)
blender_device      ``auto`` (default: GPU if available), ``gpu``, ``cpu``
room                Room folder (:mod:`raiden_sim.render.splat`) the Blender
                    cameras render around the station; none by default
arm_spacing         Distance between the arm bases in metres (0.590, as the
                    bundle's station mounts them); 0 keeps the station's
markers             Print the base boards' ArUco grids (``rd calibrate --sim``
                    needs them); off by default, on in ``raiden-sim station``
station             ``auto`` (default): attach to a running ``raiden-sim
                    station`` (same ``config_dir``) when there is one; ``false``:
                    always build this command's own world
==================  =====================================================
"""

from __future__ import annotations

import dataclasses
import os
import platform
import re
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from raiden.hardware import HardwareBackend

from raiden_sim import __version__
from raiden_sim.arm import SimArm
from raiden_sim.assets import open_bundle
from raiden_sim.physics import Physics
from raiden_sim.render.core import RenderService
from raiden_sim.render.splat import room_info
from raiden_sim.taskspec import load_task
from raiden_sim.world.core import build_task_world
from raiden_sim.world.layout import ic_frames, load_bank, sample_layout
from raiden_sim.world.placement import place

#: The distance between the arm bases (m), as the stations' calibrations have
#: it. The bundle's station mounts them this far apart, so the default leaves
#: the arms where they are; another value moves the right arm along the line
#: between the bases.
ARM_SPACING_M = 0.590

SUPPORTED_COMMANDS = frozenset(
    {
        "calibrate",  # fidex, with --sim-markers (a raiden-sim station's default)
        "teleop",
        "record",
        "serve",
        "replay",
        "convert",
        "visualize",
        "upload",
        "console",
    }
)
_TRUE = {"1", "true", "yes", "on"}
_OPTIONS = {
    "task",
    "seed",
    "assets",
    "camera_size",
    "fps",
    "depth",
    "viewer",
    "viewer_host",
    "viewer_port",
    "config_dir",
    "reset",
    "shadows",
    "robot",
    "renderer",
    "blender_python",
    "blender_samples",
    "blender_device",
    "room",
    "filament_device",
    "station",
    "markers",
    "arm_spacing",
}


def _config_dir(options: Mapping[str, str]) -> Path:
    return Path(
        options.get("config_dir", Path.home() / ".config" / "raiden" / "sim")
    ).expanduser()


def create_backend(options: Mapping[str, str]) -> HardwareBackend:
    """Entry point registered as the ``sim`` hardware backend.

    With a ``raiden-sim station`` running on the same configuration directory,
    the command attaches to it (:mod:`raiden_sim.live.remote`); otherwise, or with
    ``--sim-station false``, it builds a world of its own.
    """
    mode = options.get("station", "auto").lower()
    if mode not in ("auto", "false"):
        raise ValueError("--sim-station must be 'auto' or 'false'")
    if mode == "auto":
        from raiden_sim.live import wire
        from raiden_sim.live.host import live_station

        path = wire.socket_path(_config_dir(options))
        if live_station(path):
            from raiden_sim.live.remote import AttachedSimBackend

            return AttachedSimBackend(options, path)
    return SimBackend(options)


class SimBackend(HardwareBackend):
    name = "sim"
    capabilities = frozenset()
    supported_commands = SUPPORTED_COMMANDS
    data_namespace = "sim"

    def __init__(self, options: Mapping[str, str] | None = None):
        options = dict(options or {})
        unknown = set(options) - _OPTIONS
        if unknown:
            raise ValueError(
                "Unknown simulator options: "
                + ", ".join(f"--sim-{k}" for k in sorted(unknown))
            )
        # MUJOCO_GL is defaulted in raiden_sim/__init__.py: mujoco is imported by now.
        self.options = options
        # Raiden's config module reads these at import time, and building the world
        # imports Raiden code (the calibration's frame stamp, the boards' markers,
        # the database): set them first, as raiden.hardware.activate() would.
        self._config_dir = _config_dir(options)
        os.environ["RAIDEN_CONFIG_DIR"] = str(self._config_dir)
        os.environ["RAIDEN_DATA_NAMESPACE"] = self.data_namespace
        self.task = load_task(options.get("task", "hang_mugs"))
        self.seed = int(options.get("seed", 0))
        self.ic_repeat = False  # each new episode: the next IC (False) or the same one
        self.reset_mode = options.get("reset", "episode")
        if self.reset_mode not in ("episode", "never"):
            raise ValueError("--sim-reset must be 'episode' or 'never'")
        self.robot = options.get("robot", self.task.robot)
        components = [("robots", self.robot), ("stations", self.task.station)] + [
            ("objects", a) for a in self.task.asset_ids()
        ]
        self.bundle = open_bundle(options.get("assets"), components)
        self.station_meta = self.bundle.component("stations", self.task.station).meta
        room = options.get("room")
        self.room = None
        if room:  # read now, so a bad room folder fails before the station starts
            self.room = {"path": str(Path(room).resolve()), **room_info(room)}
        size = options.get("camera_size")
        camera_size = tuple(int(v) for v in size.lower().split("x")) if size else None
        self._ic_frames = ic_frames(self.task, self.bundle)
        self.markers = options.get("markers", "false").lower() in _TRUE
        self.world = build_task_world(
            self.task,
            self.bundle,
            camera_size=camera_size,
            robot=self.robot,
            markers=self.markers,
        )
        self.arm_spacing = float(options.get("arm_spacing", ARM_SPACING_M))
        if self.arm_spacing:
            self._set_arm_spacing(self.arm_spacing)
        self.physics = Physics(self.world)
        self._layout_condition = None
        self._grains: dict[str, int] = {}
        self.fields = _start_fields(self.world, self.physics)
        self.reset_layout(self.seed)
        self._episode = 0
        self.fps = float(options.get("fps", 30))
        self.renderer = RenderService(
            self.physics,
            self.world.cameras,
            fps=self.fps,
            depth=options.get("depth", "false").lower() in _TRUE,
            shadows=options.get("shadows", "auto").lower(),
            renderer=options.get("renderer", "mujoco").lower(),
            blender={
                "python": options.get("blender_python"),
                "samples": int(options.get("blender_samples", 16)),
                "device": options.get("blender_device", "auto").lower(),
                "bundle": self.bundle,
                "robot": self.robot,
                "station": self.task.station,
                "room": room,
            },
            filament_device=options.get("filament_device", "auto").lower(),
        )
        from raiden_sim.world.station import write_station_config

        write_station_config(self._config_dir, self.world, self.fps)
        self._arms_lock = threading.Lock()
        self._live_arms: dict[str, SimArm] = {}
        self._fk_lock, self._fk_data = threading.Lock(), None
        self._seed_database()
        self.physics.start()
        self.renderer.start()
        self.viewer = None
        if options.get("viewer", "true").lower() in _TRUE:
            from raiden_sim.live.viewer import start_viewer

            self.viewer = start_viewer(
                self,
                host=options.get("viewer_host", "127.0.0.1"),
                port=int(options.get("viewer_port", 8090)),
            )
        print(
            f"[sim] {self.task.name}: {self.task.description.strip()}\n"
            f"[sim] assets {self.bundle.source} (manifest {self.bundle.manifest_sha256[:12]}), "
            f"MuJoCo {self._mujoco_version()}, config {self._config_dir}",
            flush=True,
        )

    @staticmethod
    def _mujoco_version() -> str:
        import mujoco

        return mujoco.__version__

    def _set_arm_spacing(self, spacing: float) -> None:
        """Move the right arm (with the board bolted to it) to ``spacing`` metres from
        the left one, along the line the station's mounts give, as a station
        calibration's bimanual transform would (:func:`raiden_sim.world.station.apply_calibration`)."""
        import mujoco

        from raiden_sim.world.station import apply_calibration

        model = self.world.model
        data = mujoco.MjData(model)
        data.qpos[:] = self.world.home_qpos
        mujoco.mj_kinematics(model, data)
        poses = {}
        for side, idx in self.world.arms.items():
            T = np.eye(4)
            T[:3, :3] = data.xmat[idx.base_body].reshape(3, 3)
            T[:3, 3] = data.xpos[idx.base_body]
            poses[side] = T
        left_from_right = np.linalg.inv(poses["left"]) @ poses["right"]
        t = left_from_right[:3, 3]
        if abs(np.linalg.norm(t) - spacing) < 1e-4:
            return
        left_from_right[:3, 3] = t * (spacing / np.linalg.norm(t))
        self.world, _ = apply_calibration(
            self.world,
            {
                "bimanual_transform": {
                    # Raiden's convention: maps left-base points into the right base.
                    "right_base_to_left_base": np.linalg.inv(left_from_right).tolist()
                }
            },
        )

    def _seed_database(self) -> None:
        """Register this scene's station task names in the sim recording database."""
        from raiden.db.database import RaidenDB  # after __init__ set the config dir

        db = RaidenDB(self._config_dir / "db")
        for name in self.task.station_tasks or (self.task.name,):
            if db.get_task_by_name(name) is None:
                db.add_task(name, self.task.description.strip())

    # -- HardwareBackend ----------------------------------------------------------
    def config_dir(self) -> Path:
        return self._config_dir

    def station_name(self) -> str:
        return f"sim-{platform.node().split('.')[0] or 'unknown'}"

    def missing_can_interfaces(self, interfaces: Sequence[str]) -> list[str]:
        # Followers are simulated; leader buses must exist for real leaders.
        leaders = [name for name in interfaces if "leader" in name]
        if not leaders:
            return []
        from raiden.hardware import StationBackend

        return StationBackend().missing_can_interfaces(leaders)

    def make_arm(self, *, role: str, side: str, channel: str, gripper_type):
        self.check()
        if role == "leader":
            from raiden.hardware import StationBackend

            return StationBackend().make_arm(
                role=role, side=side, channel=channel, gripper_type=gripper_type
            )
        with self._arms_lock:
            if self.reset_mode == "episode" and not any(
                not a.closed for a in self._live_arms.values()
            ):
                self.new_episode()
            idx = self.world.arms[side]
            arm = SimArm(
                self.physics.ports[side],
                joint_limits=self.world.model.jnt_range[idx.joints[:6]],
                info={
                    "sim": True,
                    "backend": "raiden_sim",
                    "task": self.task.name,
                    "side": side,
                },
            )
            self._live_arms[side] = arm
            return arm

    def make_camera(self, *, name: str, camera_type: str, serial: Any, fps: int):
        self.check()
        if name not in self.world.cameras:
            raise ValueError(f"The simulated station has no camera {name!r}")
        from raiden_sim.camera import SimCamera

        identity = {
            "raiden_sim": __version__,
            "assets": self.bundle.provenance(),
            "task": self.world.provenance["task"],
        }
        return SimCamera(self.world.cameras[name], self.renderer, identity)

    def provenance(self) -> Mapping[str, Any]:
        return {
            "backend": "sim",
            "raiden_sim": __version__,
            "raiden_sim_git": _git_state(),
            "mujoco": self._mujoco_version(),
            "assets": self.bundle.provenance(),
            "layout_seed": self._layout_seed,
            "calibration_markers": self.markers,
            "arm_spacing_m": self.arm_spacing or None,
            "layout_condition": self._layout_condition,
            "grains": dict(self._grains),
            "fields": {name: f.summary() for name, f in self.fields.items()},
            **({"room": self.room} if self.room else {}),
            **self.world.provenance,
        }

    def teleop_pad(self):
        """The 3D view's gizmos, gripper sliders and pedal buttons (``rd ... --control viser``)."""
        if self.viewer is None:
            return None
        if (
            getattr(self, "_pad", None) is None
            or self._pad.server is not self.viewer.server
        ):
            from raiden_sim.live.pad import TeleopPad

            self._pad = TeleopPad(self.viewer.server)
        return self._pad

    def viser_server(self):
        """The 3D view's viser server (``rd teleop --control viser`` adds its gizmos there)."""
        return self.viewer.server if self.viewer is not None else None

    def grasp_pose(self, side: str, joints: Sequence[float]) -> np.ndarray:
        """World pose (4x4) of ``side``'s grasp site with its arm at ``joints``, on a private copy of the state."""
        import mujoco

        with self._fk_lock:
            if self._fk_data is None:
                self._fk_data = mujoco.MjData(self.world.model)
            data = self._fk_data
            data.qpos[self.world.arms[side].qpos[:6]] = np.asarray(joints, dtype=float)[
                :6
            ]
            mujoco.mj_kinematics(self.world.model, data)
            site = self.world.model.site(f"{side}/grasp_site").id
            T = np.eye(4)
            T[:3, :3] = data.site_xmat[site].reshape(3, 3)
            T[:3, 3] = data.site_xpos[site]
            return T

    def close(self) -> None:
        if self.viewer is not None:
            self.viewer.stop()
            self.viewer = None
        self.renderer.stop()
        self.physics.stop()

    # -- simulation control -------------------------------------------------------
    def check(self) -> None:
        for part in (self.physics, self.renderer):
            if part.error is not None:
                raise RuntimeError(
                    f"Simulation stopped: {part.error!r}"
                ) from part.error

    def new_episode(self) -> None:
        """Reset arms to rest and objects to the next seeded layout (the same one with ``ic_repeat``)."""
        self._layout_seed = self.seed + (0 if self.ic_repeat else self._episode)
        self._episode += 1
        self.reset_layout(self._layout_seed)

    # -- initial conditions (the station's IC picker) -----------------------------
    def ic_banks(self) -> dict[str, str]:
        """The task's IC banks by distribution (``id``, ``ood``), when its layout uses one."""
        bank = self.task.layout.get("bank")
        if self.task.layout.get("sampler") != "bank" or not bank:
            return {}
        out = {}
        for kind in ("id", "ood"):
            name = re.sub(r"_(id|ood)$", f"_{kind}", bank)
            try:
                load_bank(name, self.bundle)
            except (FileNotFoundError, KeyError, ValueError):
                continue
            out[kind] = name
        return out

    def ic_bank(self) -> str | None:
        """The distribution of the bank in use (``id`` or ``ood``), if any."""
        bank = self.task.layout.get("bank")
        return next((k for k, p in self.ic_banks().items() if p == bank), None)

    def ic_ids(self) -> list[str]:
        """The configuration ids of the bank in use, in seed order."""
        bank = self.task.layout.get("bank")
        if not bank:
            return []
        return [c["id"] for c in load_bank(bank, self.bundle)[0]["configurations"]]

    def use_ic_bank(self, kind: str) -> None:
        """Sample later layouts from the task's ``kind`` bank (``id`` or ``ood``)."""
        banks = self.ic_banks()
        if kind not in banks:
            raise ValueError(f"{self.task.name} has no {kind!r} IC bank")
        self.task = dataclasses.replace(
            self.task, layout={**self.task.layout, "bank": banks[kind]}
        )

    def place_ic(self, index: int) -> None:
        """Arms to rest and objects to IC ``index`` of the bank (or layout seed ``index``).

        Each later episode starts from the next IC, or from this one again with
        ``ic_repeat``."""
        self.seed, self._episode = int(index), 0
        self.reset_layout(self.seed)

    def reset_objects(self, seed: int) -> None:
        """Move objects to the layout for ``seed``; arms stay where they are."""
        self.reset_layout(seed, keep_arms=True)

    def reset_layout(self, seed: int, *, keep_arms: bool = False) -> None:
        layout = sample_layout(
            self.task.layout,
            self.station_meta,
            seed,
            ic_frames=self._ic_frames,
            bundle=self.bundle,
        )
        condition = getattr(layout, "condition", None) or {}
        self._place(layout, keep_arms=keep_arms, seed=condition.get("seed", seed))
        self._layout_seed = seed
        self._layout_condition = getattr(layout, "condition", None)

    def apply_condition(
        self, condition: Mapping[str, Any], *, keep_arms: bool = True
    ) -> None:
        """Place every task object at a saved initial condition (world frame).

        ``condition["objects"]`` maps each task object to ``position`` (metres)
        and ``quaternion_xyzw``, as in ``raiden.initial_conditions/1`` files.
        """
        objects = condition.get("objects")
        if not isinstance(objects, Mapping):
            raise ValueError("An initial condition needs an 'objects' mapping")
        expected = {
            o.name for o in self.task.objects if o.kind not in ("granular", "field")
        }
        if set(objects) != expected:
            raise ValueError(
                f"Initial condition objects {sorted(objects)} differ from the "
                f"task's {sorted(expected)}"
            )
        poses = {}
        for name, entry in objects.items():
            pos = np.asarray(entry["position"], dtype=float)
            quat = np.asarray(entry["quaternion_xyzw"], dtype=float)
            if pos.shape != (3,) or quat.shape != (4,):
                raise ValueError(f"{name}: expected a 3-D position and xyzw quaternion")
            norm = float(np.linalg.norm(quat))
            if not np.isfinite([*pos, norm]).all() or norm < 1e-9:
                raise ValueError(f"{name}: nonfinite or zero pose")
            poses[name] = (tuple(pos), tuple(quat / norm))
        current = sample_layout(
            self.task.layout,
            self.station_meta,
            self._layout_seed,
            ic_frames=self._ic_frames,
            bundle=self.bundle,
        )
        for name in expected ^ {o.name for o in self.task.objects}:
            poses[name] = current[name]
        layout = type(current)(
            poses, areas=getattr(current, "areas", {}), supports={}, condition=None
        )
        self._place(layout, keep_arms=keep_arms, seed=self._layout_seed)
        self._layout_seed = condition.get("seed", self._layout_seed)
        self._layout_condition = {"condition": condition.get("id")}

    def _place(self, layout, *, keep_arms: bool, seed: int = 0) -> None:
        base = self.world.home_qpos.copy()
        if keep_arms:
            snapshot = self.physics.snapshot()
            for idx in self.world.arms.values():
                base[idx.qpos] = snapshot.qpos[idx.qpos]
        with self.physics.lock:
            placed = place(self.world, layout, base, seed=seed)
            self._grains = placed.grains
            for name, state in self.fields.items():
                centre, radius = placed.areas[name]
                state.reset(placed, centre, radius, seed=seed)
            self.physics.reset(placed.qpos, placed.mocap, keep_targets=keep_arms)


def _start_fields(world, physics) -> dict[str, Any]:
    """A live state per surface field, stepped with the physics."""
    if not world.fields:
        return {}
    from raiden_sim.world.spill import SpillField

    fields = {name: SpillField(world, name) for name in world.fields}
    for state in fields.values():
        physics.on_step.append(state.step)
        physics.snapshot_extras[state.name] = state.texture
    return fields


_GIT: dict[str, Any] = {}


def _git_state() -> dict[str, Any] | None:
    """The checkout raiden-sim runs from (commit and whether it has changes)."""
    if "state" not in _GIT:
        import subprocess

        root = Path(__file__).resolve().parents[1]
        state = None
        if (root / ".git").exists():
            try:
                run = lambda *a: subprocess.run(  # noqa: E731
                    ["git", "-C", str(root), *a],
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=True,
                ).stdout.strip()
                state = {
                    "commit": run("rev-parse", "HEAD"),
                    "dirty": bool(run("status", "--porcelain", "--untracked-files=no")),
                }
            except (OSError, subprocess.SubprocessError):
                state = None
        _GIT["state"] = state
    return _GIT["state"]
