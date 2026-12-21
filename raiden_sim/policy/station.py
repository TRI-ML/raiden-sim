"""A served model drives the running ``raiden-sim station``.

The policy attaches like any ``rd --sim`` command (the station's arms and
cameras) and plays the model's plans at 30 Hz of wall-clock time with the
executor of :mod:`raiden_sim.policy.executor`, as the stations do. A dense
model's plan counts from the tick it arrives on; a chunk model's arms hold
while it plans. The arms start from home; an e-stop, the time limit or Ctrl+C
(the panel's Stop) holds the arms for a second and sends them home.

The gripper state is what the station measures (its carriage), and the
frames are the station's renderer's.
"""

from __future__ import annotations

import signal
import sys
import threading
import time

import cv2
import numpy as np

from raiden_sim.policy import clients as policy_clients
from raiden_sim.policy.episode import TASKS
from raiden_sim.policy.executor import CONTROL_HZ, EStop, Executor, arm_commands


class _LatestFrames:
    """Each camera's newest frame, grabbed on its own thread."""

    def __init__(self, cameras):
        self._frames: dict[str, np.ndarray] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._threads = [
            threading.Thread(target=self._grab, args=(cam,), daemon=True)
            for cam in cameras
        ]
        for t in self._threads:
            t.start()

    def _grab(self, cam) -> None:
        while not self._stop.is_set():
            if cam.grab():
                with self._lock:
                    self._frames[cam.name] = cam.get_frame().color

    def latest(self, names) -> dict | None:
        with self._lock:
            if not all(n in self._frames for n in names):
                return None
            return {n: self._frames[n] for n in names}

    def close(self) -> None:
        self._stop.set()
        for t in self._threads:
            t.join(timeout=2.0)


def run(
    model: str,
    server: str,
    *,
    prompt: str | None = None,
    seconds: float = 0.0,
    config_dir: str | None = None,
) -> int:
    """Drive the running station (the one on ``config_dir``, as its ``--config-dir``);
    returns 2 after an e-stop, else 0."""
    from raiden.hardware import activate

    from raiden_sim.backend import create_backend
    from raiden_sim.live.remote import AttachedSimBackend

    backend = create_backend({"config_dir": config_dir} if config_dir else {})
    if not isinstance(backend, AttachedSimBackend):
        backend.close()
        sys.exit("No station is running: start `raiden-sim station`, or pass --task.")
    activate(backend)
    from raiden import _config
    from raiden.recorder import load_cameras_from_config
    from raiden.robot.controller import RobotController

    from raiden_sim.taskspec import load_task

    task = load_task(backend.info["task"])
    station_task = task.station_tasks[0] if task.station_tasks else task.name
    prompt = prompt or policy_clients.PROMPTS.get(station_task)
    if not prompt:
        sys.exit(f"No prompt for {station_task}; pass --prompt.")
    if station_task not in TASKS:
        print(f"[policy] {station_task} is not one of the models' tasks", flush=True)
    client = policy_clients.connect(model, server, prompt)
    if client.needs_depth:
        sys.exit(
            "This Flex-pi server wants depth, which needs the episode's own renderer: "
            "serve it RGB only (--infer-present-pointmap false) or pass --task."
        )
    settings = policy_clients.SETTINGS[model]
    print(f"[policy] {model} at {server} on {station_task}: {prompt!r}", flush=True)

    controller = RobotController(use_right_leader=False, use_left_leader=False)
    controller.check_can_interfaces()
    controller.initialize_robots()
    controller.move_to_home_positions()
    left, right = controller.follower_l, controller.follower_r
    names = list(policy_clients.CAMERAS.values())
    cameras = [
        c for c in load_cameras_from_config(_config.CAMERA_CONFIG) if c.name in names
    ]
    for cam in cameras:
        cam.open()
    frames = _LatestFrames(cameras)

    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())

    def measured() -> np.ndarray:
        return np.concatenate([left.get_joint_pos(), right.get_joint_pos()])

    def observation(previous=None):
        latest = None
        while latest is None and not stop.is_set():
            latest = frames.latest(names)
            if latest is None:
                time.sleep(0.01)
        if latest is None:
            return None
        images = {  # the station's frames are BGR
            n: np.ascontiguousarray(
                policy_clients.upright(n, cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            )
            for n, im in latest.items()
        }
        return policy_clients.Observation(images, measured(), prompt, previous)

    # The server compiles on its first call (pi05: ~15 s): make it before the arms move.
    print("[policy] warming up the model (its first call compiles)...", flush=True)
    t0 = time.monotonic()
    obs = observation()
    if obs is not None:
        client.infer(obs)
    client.reset()
    print(f"[policy] warm ({time.monotonic() - t0:.1f} s); running", flush=True)

    executor = Executor(settings)
    dense = settings.plan_mode == "dense"
    two_frames = model in policy_clients.TWO_FRAMES
    pending: dict = {}
    lock = threading.Lock()

    def request(tick: int, obs) -> None:
        t = time.monotonic()
        try:
            rows = client.infer(obs)
        except Exception as error:  # noqa: BLE001 - reported by the control loop
            with lock:
                pending.update(error=error)
            return
        with lock:
            pending.update(tick=tick, rows=rows, ms=1e3 * (time.monotonic() - t))

    dt = 1.0 / CONTROL_HZ
    start = time.monotonic()
    tick, plans, latencies, status_at = 0, 0, [], start
    worker: threading.Thread | None = None
    next_query, last_obs = 0, None
    code = 0
    try:
        while not stop.is_set():
            if seconds and time.monotonic() - start > seconds:
                print("[policy] time limit reached", flush=True)
                break
            with lock:
                arrived = dict(pending)
                pending.clear()
            if "error" in arrived:
                raise arrived["error"]
            if arrived:
                executor.add(arrived["tick"], arrived["rows"], arrival=tick)
                latencies.append(arrived["ms"])
                plans += 1
            if two_frames:
                last_obs, before = observation(), last_obs
            if dense:
                idle = worker is None or not worker.is_alive()
                if idle and tick >= next_query:
                    obs = last_obs if two_frames else observation()
                    if obs is not None:
                        obs.previous = before if two_frames else None
                        worker = threading.Thread(
                            target=request, args=(tick, obs), daemon=True
                        )
                        worker.start()
                        next_query = tick + settings.query_every
            elif executor.query_due(tick):
                # stop and go: the arms hold their last command while the model plans
                t = time.monotonic()
                obs = observation()
                if obs is None:
                    break
                executor.add(tick, client.infer(obs))
                latencies.append(1e3 * (time.monotonic() - t))
                plans += 1
                start += time.monotonic() - t
            command = executor.step(tick, measured)
            if command is not None:
                l7, r7 = arm_commands(command)
                left.command_joint_pos(l7)
                right.command_joint_pos(r7)
            tick += 1
            now = time.monotonic()
            if now - status_at >= 2.0:
                lat = f"{np.median(latencies[-10:]):.0f} ms" if latencies else "-"
                print(
                    f"[policy] {tick / CONTROL_HZ:5.1f} s  plans {plans}  inference {lat}",
                    flush=True,
                )
                status_at = now
            time.sleep(max(0.0, start + tick * dt - time.monotonic()))
    except EStop as error:
        print(f"[policy] E-STOP: {error}", flush=True)
        code = 2
    finally:
        hold = measured()
        for _ in range(int(CONTROL_HZ)):  # hold a second, then home
            left.command_joint_pos(hold[:7])
            right.command_joint_pos(hold[7:])
            time.sleep(dt)
        frames.close()
        for cam in cameras:
            cam.close()
        controller.move_to_home_positions()
        client.close()
        backend.close()
        print(f"[policy] stopped after {plans} plans", flush=True)
    return code
