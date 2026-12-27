"""A served model runs a task on its own simulated station, as the policies were evaluated.

Each episode places one initial condition (IC) of the task's ID or OOD bank
and puts the station where the real one was calibrated when the IC's
demonstration was recorded: the right arm (levelled to the station's usual
height and tilt), the scene cameras and the wrist cameras, with Raiden's grasp
site in the wrist as the station's wrist calibrations put it. The arms start
from a real demonstration's first state at home. Physics runs as fast as it
can, not in real time, while the 30 Hz executor of
:mod:`raiden_sim.policy.executor` plays the plans.

Observations are what the stations sent: 1280 x 720 RGB from the ego and
wrist cameras, rendered by Blender with the station's look in the station's
Gaussian-splat room (:mod:`raiden_sim.policy.look`), and the 14 measured
joints with 1 mrad of sensor noise and the Fin Ray grippers read as the
stations read them. ``filament`` and ``mujoco`` render faster, without the look
or the room.

Each episode writes an mp4 per camera (10 fps) and a JSON trace: the commands
and measured joints every 0.1 s, the plans' ticks and the timing.
"""

from __future__ import annotations

import dataclasses
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import mujoco
import numpy as np

from raiden_sim.policy import clients as policy_clients
from raiden_sim.policy.executor import CONTROL_HZ, EStop, Executor, arm_commands

#: Station task -> simulation task.
TASKS = {
    "HangMugs": "hang_mugs",
    "PlaceTeaBagInTeapot": "place_teabag_in_teapot",
    "SweepBeans": "sweep_beans",
    "MakeCoffee": "make_coffee",
    "ToastBread": "toast_bread",
    "CleanUpSpill": "clean_up_spill",
    "BuildSprinkler": "build_sprinkler",
    "SortUtensils": "sort_utensils",
    "BikeRotorToolUse": "bike_rotor_tool_use",
}
#: Episode length (s) per task.
TIME_LIMIT_S = {
    "PlaceTeaBagInTeapot": 67.5,
    "ToastBread": 90.0,
    "CleanUpSpill": 240.0,
    "BuildSprinkler": 300.0,
}
DEFAULT_TIME_LIMIT_S = 135.0
#: The gripper the policies were evaluated with, over the tasks' settings.
GRIPPER = {
    "finray_sheet_friction": 1.2,
    "finray_tpu_friction": 0.4,
    "torsional_friction": 0.02,
    "solimp": [0.6, 0.99, 0.0005],
    "rolling_friction": 0.01,
    "finray_visual": True,
    "finray_visual_spread_mm": 8,
    "finray_visual_rigid_width": True,
}
#: Material parameters over the pinned materials', per task.
MATERIALS = {
    "ToastBread": {"bread": {"skin_smooth": True, "friction": [1.5, 0.005, 0.0001]}},
}
COMMON_MATERIALS = {"bread": {"skin_smooth": True}}
RENDER_SIZE = (1280, 720)
#: The cameras the video shows, and its rate.
VIDEO = ("scene_camera", "ego_camera", "left_wrist_camera", "right_wrist_camera")
VIDEO_FPS = 10
#: Sensor noise on the measured joints (rad).
JOINT_NOISE = 0.001
#: Blender: render size relative to the cameras', samples, CPU threads.
BLENDER_SCALE = 0.35
BLENDER_SAMPLES = 16
BLENDER_THREADS = 8
SIDES = ("left", "right")
BUILT_FIELDS = (
    "actuator_gainprm",
    "actuator_biasprm",
    "geom_contype",
    "geom_conaffinity",
)


def parse_ics(text: str) -> list[int]:
    """``0-4,7`` -> [0, 1, 2, 3, 4, 7]."""
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def with_bank(task, ood: bool):
    """The task drawing its ICs from its ID or OOD bank (``<task>_id``, ``<task>_ood``)."""
    if not ood:
        return task
    bank = re.sub(r"_id$", "_ood", task.layout["bank"])
    return dataclasses.replace(task, layout={**task.layout, "bank": bank})


def _materials(task, station_task: str):
    import yaml

    from raiden_sim.world.materials import parse_material

    params = {**COMMON_MATERIALS}
    for obj, p in MATERIALS.get(station_task, {}).items():
        params[obj] = {**params.get(obj, {}), **p}
    pinned = task.materials()
    out = {}
    for obj, p in params.items():
        if obj not in pinned:
            continue
        raw = yaml.safe_load(Path(pinned[obj].source).read_text())
        raw["params"] = {**raw.get("params", {}), **p}
        out[obj] = parse_material(raw, source=f"{pinned[obj].ref} with {p}")
    return out


def _subtree(model, root: int) -> set[int]:
    out = set()
    for b in range(model.nbody):
        x = b
        while x > 0 and x != root:
            x = int(model.body_parentid[x])
        if x == root:
            out.add(b)
    return out


class GripperReading:
    """What a station reports for a Fin Ray gripper: its carriage minus the fingers' give.

    ``max(closed, carriage - squeeze / k / travel)``, squeeze the gripper's
    force per finger, ``k`` the task's constant or, where a task's grasps
    differ, that of the object the fingers press hardest.
    """

    def __init__(self, world, table: dict, station_task: str):
        entry = table["tasks"].get(station_task) or {}
        self.world = world
        self.k = float(entry.get("k", table["default_k"]))
        self.closed = float(table["closed"])
        self.objects = {o: float(k) for o, k in (entry.get("objects") or {}).items()}
        self.fingers, self.body_part, self.flex_part = {}, {}, {}
        if self.objects:
            m = world.model
            for side in SIDES:
                left = int(m.jnt_bodyid[m.joint(f"{side}/left_finger").id])
                right = int(m.jnt_bodyid[m.joint(f"{side}/right_finger").id])
                self.fingers[side] = _subtree(m, left) | _subtree(m, right)
            for name, part in world.parts.items():
                if (
                    getattr(part, "flex", None) is not None
                    and part.kind == "deformable"
                ):
                    self.flex_part[int(part.flex)] = name
                elif getattr(part, "body", -1) >= 0:
                    for b in _subtree(m, int(part.body)):
                        self.body_part[b] = name
        self._force = np.zeros(6)

    def _k(self, side: str, data) -> float:
        if not self.objects:
            return self.k
        m, push = self.world.model, {}
        for c in range(data.ncon):
            con = data.contact[c]
            g1, g2 = int(con.geom[0]), int(con.geom[1])
            b1 = int(m.geom_bodyid[g1]) if g1 >= 0 else -1
            b2 = int(m.geom_bodyid[g2]) if g2 >= 0 else -1
            if b1 in self.fingers[side]:
                other = (
                    self.flex_part.get(int(con.flex[1]))
                    if g2 < 0
                    else self.body_part.get(b2)
                )
            elif b2 in self.fingers[side]:
                other = (
                    self.flex_part.get(int(con.flex[0]))
                    if g1 < 0
                    else self.body_part.get(b1)
                )
            else:
                continue
            if other is None:
                continue
            mujoco.mj_contactForce(m, data, c, self._force)
            push[other] = push.get(other, 0.0) + abs(float(self._force[0]))
        held = max(push, key=push.get) if push else None
        return float(self.objects.get(held, self.k))

    def __call__(self, state: np.ndarray, data) -> np.ndarray:
        state = state.copy()
        for i, side in enumerate(SIDES):
            arm = self.world.arms[side]
            squeeze = abs(float(data.actuator_force[arm.actuators[6]])) / 2
            reading = (
                state[7 * i + 6] - squeeze / self._k(side, data) / arm.finger_travel
            )
            state[7 * i + 6] = max(self.closed, reading)
        return state


def _ffmpeg() -> str:
    exe = os.environ.get("FFMPEG") or shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


class Videos:
    """One H.264 file per camera, ``<stem>_<camera>.mp4``; the right wrist shown upright."""

    def __init__(self, stem: str, size, fps: float, names=VIDEO):
        self.size = size
        self.procs = {}
        for name in names:
            cmd = [
                *(
                    _ffmpeg(),
                    "-v",
                    "error",
                    "-y",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                ),
                *("-s", f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "-"),
                *("-c:v", "libx264", "-preset", "veryfast", "-crf", "23"),
                *("-pix_fmt", "yuv420p", "-movflags", "+faststart"),
                f"{stem}_{name}.mp4",
            ]
            self.procs[name] = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write(self, images: dict[str, np.ndarray]) -> None:
        import cv2

        for name, proc in self.procs.items():
            image = policy_clients.upright(name, images[name])
            if image.shape[1] != self.size[0]:
                image = cv2.resize(image, self.size, interpolation=cv2.INTER_AREA)
            proc.stdin.write(np.ascontiguousarray(image).tobytes())

    def close(self) -> None:
        for proc in self.procs.values():
            proc.stdin.close()
            proc.wait()


class Episode:
    """A task, a model server and the evaluation's station; :meth:`run` plays one IC.

    ``renderer`` is ``blender`` (the evaluations' observations), ``filament``
    or ``mujoco``. ``video`` writes the four cameras' mp4s next to the trace.
    """

    def __init__(
        self,
        task: str,
        model: str,
        server: str,
        *,
        ood: bool = False,
        renderer: str = "blender",
        video: bool = True,
        prompt: str | None = None,
        assets: str | None = None,
        client=None,
        ego_bump: tuple[float, float] | None = None,
        ego_bump_distribution: str = "gauss",
    ):
        from raiden_sim.assets import open_bundle
        from raiden_sim.taskspec import load_task
        from raiden_sim.world.core import build_task_world
        from raiden_sim.world.layout import ic_frames
        from raiden_sim.world.station import raiden_grasp_fk

        if task not in TASKS:
            raise ValueError(f"Unknown task {task!r}; one of {', '.join(TASKS)}")
        if renderer not in ("blender", "filament", "mujoco"):
            raise ValueError("renderer must be blender, filament or mujoco")
        if ego_bump is not None:
            from raiden_sim.policy.camera_noise import sample_ego_bump

            sample_ego_bump(task, 0, *ego_bump, ego_bump_distribution)
        self.ego_bump = ego_bump
        self.ego_bump_distribution = ego_bump_distribution
        self._ego_bump_hidden = ()
        self.station_task, self.model_name = task, model
        self.renderer, self.video, self.ood = renderer, video, ood
        self.settings = policy_clients.SETTINGS[model]
        self.two_frames = model in policy_clients.TWO_FRAMES
        self.prompt = prompt or policy_clients.PROMPTS[task]
        self.bundle = open_bundle(assets)
        spec = with_bank(load_task(TASKS[task]), ood)
        spec = dataclasses.replace(spec, gripper={**spec.gripper, **GRIPPER})
        self.task = spec
        self.world = build_task_world(
            spec, self.bundle, camera_size=RENDER_SIZE, materials=_materials(spec, task)
        )
        self.frames = ic_frames(spec, self.bundle)
        # Episodes change these (the arms' gains, the threads' contacts): each
        # starts from the model as built.
        m = self.world.model
        self._built = {name: getattr(m, name).copy() for name in BUILT_FIELDS}
        self.calibrations = {}
        self.wrist_chain = self._json("calibrations/wrist_chain.json")["robots"]
        self.fk = raiden_grasp_fk()
        self.homes = np.asarray(self._json("policy/home_states.json")["tasks"][task])
        table = self._json("policy/gripper_reading.json")
        self.reading = GripperReading(self.world, table, task)
        self.look = None
        self.albedo = {}
        if renderer == "blender":
            self.look = self._json("policy/look.json")
            self._prepare_look()
        self.cameras = None  # the renderer, made at the first episode
        self.names = sorted(
            set(policy_clients.CAMERAS.values()) | set(VIDEO if video else ())
        )
        self.client = client or policy_clients.connect(model, server, self.prompt)
        if getattr(self.client, "needs_depth", False):
            self.client.check_depth()

    def _json(self, relative: str) -> dict:
        return json.loads(self.bundle.file(relative).read_text())

    def _prepare_look(self) -> None:
        """The look's colours in the model's materials (Blender exports them)."""
        from raiden_sim.policy import look

        m, lk = self.world.model, self.look
        station = (lk.get("tasks") or {}).get(self.station_task, {}).get("station")
        look.tint_materials(m, lk, self.task, station)
        look.set_pads(m, lk)
        for name, factor in (lk.get("surface_albedo") or {}).items():
            self.albedo[name] = float(factor)
            look.brighten(m, name, float(factor))

    def calibration(self, station: str) -> dict:
        if station not in self.calibrations:
            self.calibrations[station] = self._json(f"calibrations/{station}.json")
        return self.calibrations[station]

    def place_station(self, demo: str) -> str:
        """The station as calibrated when ``demo`` was recorded; returns the station's name."""
        from raiden_sim.world.station import apply_calibration

        station = demo.split("_")[0]
        calibration = self.calibration(station)
        stations = self.wrist_chain[self.task.robot]["stations"]
        chain = stations.get(station) or stations["all"]
        self.world, _ = apply_calibration(
            self.world,
            calibration,
            fk=self.fk,
            wrist_chain={side: chain[side] for side in SIDES},
            level=np.asarray(calibration["level_reference"], dtype=float),
        )
        return station

    def perturb_camera(self, seed: int) -> dict | None:
        """Apply the task/seed's draw after placing the nominal station."""
        if self.ego_bump is None:
            return None
        from types import MappingProxyType

        from raiden_sim.policy.camera_noise import apply_ego_bump

        # A reused episode must not inherit the previous IC's mount exclusions.
        camera = self.world.cameras["ego_camera"]
        camera = dataclasses.replace(
            camera,
            hide_geoms=tuple(
                g for g in camera.hide_geoms if g not in self._ego_bump_hidden
            ),
        )
        self.world = dataclasses.replace(
            self.world,
            cameras=MappingProxyType({**self.world.cameras, "ego_camera": camera}),
        )
        self.world, receipt = apply_ego_bump(
            self.world,
            self.station_task,
            seed,
            ",".join(map(str, self.ego_bump)),
            distribution=self.ego_bump_distribution,
        )
        self._ego_bump_hidden = tuple(receipt["mount_hidden"])
        return receipt

    def _renderer(self, station: str):
        from raiden_sim.policy.render import BlenderCameras, PlainCameras

        if self.renderer == "blender":
            key = (station, self.cameras_key())
            if self.cameras is None or self.cameras.key != key:
                if self.cameras is not None:
                    self.cameras.close()
                room = self.calibration(station)["room"]
                self.cameras = BlenderCameras(
                    self.world,
                    self.bundle,
                    self.names,
                    self.look,
                    self.station_task,
                    station,
                    room,
                    scale=BLENDER_SCALE,
                    samples=BLENDER_SAMPLES,
                    threads=BLENDER_THREADS,
                )
                self.cameras.key = key
        elif self.cameras is None or (
            self.ego_bump is not None and self.cameras.key != self.cameras_key()
        ):
            if self.cameras is not None:
                self.cameras.close()
            self.cameras = PlainCameras(self.world, self.names, self.renderer)
            self.cameras.key = self.cameras_key()
        self.cameras.world = self.world
        return self.cameras

    def cameras_key(self) -> tuple:
        """Renderer setup: camera intrinsics and per-camera geometry exclusions."""
        return tuple(
            (
                n,
                tuple(np.round(np.asarray(self.world.cameras[n].K, float), 2).ravel()),
                self.world.cameras[n].hide_geoms,
            )
            for n in self.names
        )

    def run(
        self, ic: int, out: Path | None = None, seconds: float | None = None
    ) -> dict:
        """Play IC ``ic``; writes ``<out>/<Task>_<id|ood>_<ic>{.json,_<camera>.mp4}``."""
        from raiden_sim.arm import FOLLOWER_KD, FOLLOWER_KP, set_arm_qpos
        from raiden_sim.physics import Physics
        from raiden_sim.world.layout import sample_layout
        from raiden_sim.world.placement import place

        self.client.reset()
        layout = sample_layout(
            self.task.layout,
            self.world.station,
            ic,
            ic_frames=self.frames,
            bundle=self.bundle,
        )
        condition = layout.condition or {}
        seed = condition.get("seed", ic)  # the evaluations' seed for this IC
        station = self.place_station(condition["demo"])
        camera_perturbation = self.perturb_camera(seed)
        world = self.world
        for name, value in self._built.items():
            getattr(world.model, name)[:] = value
        cameras = self._renderer(station)
        physics = Physics(world, realtime=False)
        for port in physics.ports.values():
            port.set_gains(FOLLOWER_KP, FOLLOWER_KD)
        base = world.home_qpos.copy()
        start = self.homes[seed % len(self.homes)]
        set_arm_qpos(world, base, "left", start[:7])
        set_arm_qpos(world, base, "right", start[7:])
        placed = place(world, layout, base, seed=seed)
        fields = self._fields(world, placed, physics, seed)
        phys = world.task.effective_physics()
        if phys.get("thread_nut"):
            from raiden_sim.world.thread import ThreadState

            threads = ThreadState(
                world, physics.data, self.bundle, phys["thread_nut"], physics.control_dt
            )
            physics.on_reset.append(threads.reset)
            physics.on_step.append(threads.step)
        physics.reset(placed.qpos, placed.mocap)
        data, ports = physics.data, physics.ports
        for i, side in enumerate(SIDES):
            ports[side].command(start[7 * i : 7 * i + 7])
        cameras.start(fields)
        noise = np.random.default_rng(1000 + seed)

        def joints():
            return np.concatenate([ports[s].measured()[0] for s in SIDES])

        def measured():
            return joints() + noise.normal(0, JOINT_NOISE, 14)

        def observed():
            return self.reading(measured(), data)

        intrinsics = {n: np.asarray(world.cameras[n].K, float) for n in self.names}

        def observation(images, state, previous=None):
            images = {
                n: np.ascontiguousarray(policy_clients.upright(n, images[n]))
                for n in policy_clients.CAMERAS.values()
            }
            return policy_clients.Observation(
                images, state, self.prompt, previous=previous, intrinsics=intrinsics
            )

        s = self.settings
        executor = Executor(s)
        dt = physics.control_dt
        limit = seconds or TIME_LIMIT_S.get(self.station_task, DEFAULT_TIME_LIMIT_S)
        bank = "ood" if self.ood else "id"
        stem = f"{self.station_task}_{bank}_{ic:02d}"
        videos = None
        if out is not None and self.video:
            Path(out).mkdir(parents=True, exist_ok=True)
            videos = Videos(str(Path(out) / stem), RENDER_SIZE, VIDEO_FPS)
        trace = {"time_s": [], "command": [], "measured": []}
        queries, timing = [], {"render_s": 0.0, "renders": 0, "infer_s": 0.0}
        render_every = max(1, round(CONTROL_HZ / VIDEO_FPS))
        dense = s.plan_mode == "dense"
        pause_steps = int(round(s.plan_pause_s / dt))

        def render():
            t0 = time.perf_counter()
            images = cameras.render(data)
            timing["render_s"] += time.perf_counter() - t0
            timing["renders"] += 1
            return images

        estop = error = None
        previous_obs = None
        tick, k = -1, 0
        started = time.time()
        for k in range(int(limit / dt)):
            t = k * dt
            now = int(t * CONTROL_HZ + 1e-9)
            if now != tick:
                tick = now
                images = None
                if self.two_frames and dense and (tick + 1) % s.query_every == 0:
                    # the stations' frame history: the tick before each request
                    images = render()
                    previous_obs = (tick + 1, observation(images, observed()))
                query = executor.query_due(tick)
                if (
                    query
                    and not dense
                    and pause_steps
                    and executor.previous is not None
                ):
                    # stop and go: the arms hold while the next plan is made
                    left, right = arm_commands(executor.previous)
                    for _ in range(pause_steps):
                        ports["left"].command(left)
                        ports["right"].command(right)
                        physics.step()
                if query:
                    images = render()
                    state = observed()
                    before = (
                        previous_obs[1]
                        if previous_obs and previous_obs[0] == tick
                        else None
                    )
                    obs = observation(images, state, before)
                    if self.client.needs_depth:
                        obs.right_eyes = cameras.right_eyes(
                            data, self.client.BASELINE_M
                        )
                    t0 = time.perf_counter()
                    plan = self.client.infer(obs)
                    timing["infer_s"] += time.perf_counter() - t0
                    executor.add(tick, plan)
                    queries.append(tick)
                if videos is not None and tick % render_every == 0:
                    images = images or render()
                    videos.write(images)
                try:
                    executor.step(tick, measured)
                except EStop as stop:
                    estop = str(stop)
                    break
            if executor.previous is not None:
                left, right = arm_commands(executor.previous)
                ports["left"].command(left)
                ports["right"].command(right)
            try:
                physics.step()
            except RuntimeError as err:
                error = f"{t:.2f} s: {err}"
                break
            if k % 10 == 0:
                trace["time_s"].append(round(t, 6))
                command = executor.previous
                trace["command"].append(None if command is None else command.tolist())
                trace["measured"].append(joints().tolist())
        if videos is not None:
            videos.close()
        result = {
            "task": self.station_task,
            "bank": bank,
            "ic": ic,
            "seed": seed,
            "configuration": condition.get("configuration"),
            "demo": condition.get("demo"),
            "station": station,
            "model": self.model_name,
            "prompt": self.prompt,
            "renderer": self.renderer,
            "settings": dataclasses.asdict(s),
            "sim_s": round((k + 1) * dt, 2),
            "wall_s": round(time.time() - started, 1),
            "queries": len(queries),
            "infer_ms": round(1e3 * timing["infer_s"] / max(len(queries), 1), 1),
            "render_ms": round(1e3 * timing["render_s"] / max(timing["renders"], 1), 1),
            "estop": estop,
            "error": error,
            "query_ticks": queries,
            "trace": trace,
            **(
                {"camera_perturbation": camera_perturbation}
                if camera_perturbation is not None
                else {}
            ),
        }
        if out is not None:
            Path(out).mkdir(parents=True, exist_ok=True)
            (Path(out) / f"{stem}.json").write_text(json.dumps(result) + "\n")
        return result

    def _fields(self, world, placed, physics, seed: int) -> dict:
        """Surface fields (the spill), stepped with the physics."""
        if not world.fields:
            return {}
        from raiden_sim.world.spill import SpillField

        fields = {}
        for name in world.fields:
            state = SpillField(world, name)
            factor = self.albedo.get(self.task.object(name).support)
            if factor:  # drawn in the support's colour: brightened alike
                dry = state.dry_rgb
                lin = np.where(
                    dry <= 0.04045, dry / 12.92, ((dry + 0.055) / 1.055) ** 2.4
                )
                lin = np.clip(lin * factor, 0, 1)
                state.dry_rgb = np.where(
                    lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055
                )
            state.reset(placed, *placed.areas[name], seed=seed)
            physics.on_step.append(state.step)
            fields[name] = state
        return fields

    def close(self) -> None:
        if self.cameras is not None:
            self.cameras.close()
        self.client.close()
