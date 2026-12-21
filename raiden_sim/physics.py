"""Realtime physics: one thread steps MuJoCo against the wall clock.

Station code commands arms at its own rates from its own threads, exactly as
on hardware. Each control tick this loop takes the latest command of every
arm, applies pending gain changes, advances physics by ``control_dt``, and
publishes measurements. Cameras and the viewer read consistent snapshots.

The world can be paused (the station panel's Pause): the loop stops between
ticks, station code keeps running against the frozen state, and the cameras
show the paused state. Resuming continues from wall-clock
now, so no time is fast-forwarded.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import mujoco
import numpy as np

from raiden_sim.world.core import World

_INVALID = (
    mujoco.mjtWarning.mjWARN_BADQPOS,
    mujoco.mjtWarning.mjWARN_BADQVEL,
    mujoco.mjtWarning.mjWARN_BADQACC,
)


class ArmPort:
    """Command/measurement mailbox for one simulated arm (7 values, gripper last).

    Gripper values are normalized: 1 open, 0 closed. Measurements are not
    clipped, so servo lag and contact blockage stay visible to the station.
    """

    def __init__(
        self,
        side: str,
        kp: np.ndarray,
        kd: np.ndarray,
        gripper_gains: tuple[float, float],
    ):
        self.side = side
        self.lock = threading.Lock()
        self.target = np.zeros(7)
        self.pos = np.zeros(7)
        self.vel = np.zeros(7)
        self.eff = np.zeros(7)
        self.kp = kp.copy()  # applied arm gains (6) in N m/rad, N m s/rad
        self.kd = kd.copy()
        self.default_gripper_gains = gripper_gains
        self.gripper_enabled = True
        self._pending_gains: tuple[np.ndarray, np.ndarray] | None = None

    def command(self, joint_pos) -> None:
        q = np.asarray(joint_pos, dtype=float)
        if q.shape != (7,) or not np.isfinite(q).all():
            raise ValueError(
                f"{self.side}: expected 7 finite joint targets, got {q.shape}"
            )
        with self.lock:
            self.target = q.copy()

    def set_gains(self, kp, kd) -> None:
        kp, kd = np.asarray(kp, dtype=float), np.asarray(kd, dtype=float)
        if kp.shape not in ((6,), (7,)) or kd.shape != kp.shape:
            raise ValueError("kp and kd need 6 or 7 matching values")
        if np.any(kp < 0) or np.any(kd < 0) or not np.isfinite([*kp, *kd]).all():
            raise ValueError("Gains must be finite and nonnegative")
        with self.lock:
            self._pending_gains = (kp.copy(), kd.copy())

    def measured(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        with self.lock:
            return self.pos.copy(), self.vel.copy(), self.eff.copy()


@dataclass(frozen=True)
class Snapshot:
    """A consistent copy of what cameras and the viewer need."""

    seq: int
    time: float  # simulation seconds
    wall_ns: int  # wall clock when the state was published
    qpos: np.ndarray
    mocap_pos: np.ndarray
    mocap_quat: np.ndarray
    # Per surface field, its texture (H x W x 4 uint8) at this state.
    extras: Mapping[str, np.ndarray] = field(default_factory=dict)


class Physics:
    def __init__(self, world: World, *, realtime: bool = True):
        self.world = world
        self.model = world.model
        self.data = mujoco.MjData(self.model)
        self.control_dt = float(world.task.effective_physics()["control_dt"])
        self.substeps = round(self.control_dt / self.model.opt.timestep)
        if (
            self.substeps < 1
            or abs(self.substeps * self.model.opt.timestep - self.control_dt) > 1e-9
        ):
            raise ValueError("control_dt must be a whole number of physics timesteps")
        self.realtime = realtime
        physics = world.task.effective_physics()
        self.command_delay = round(float(physics["command_delay_s"]) / self.control_dt)
        self._delay_lines: dict[str, deque] = {}
        gripper = dict(world.task.gripper)
        self.gripper_drive = gripper.get("drive", "position")
        self.gripper_max_speed = float(gripper.get("max_speed", 4.6))  # travels/s
        self._gripper_target: dict[str, float] = {}  # native finger target (m)
        self.ports: dict[str, ArmPort] = {}
        for side, idx in world.arms.items():
            gain = self.model.actuator_gainprm[idx.actuators, 0]
            damping = -self.model.actuator_biasprm[idx.actuators, 2]
            self.ports[side] = ArmPort(
                side, gain[:6], damping[:6], (float(gain[6]), float(damping[6]))
            )
        self._lock = threading.RLock()
        self._snapshot_lock = threading.Lock()
        self._snapshot: Snapshot | None = None
        self._snapshot_event = threading.Condition(self._snapshot_lock)
        self._seq = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.error: BaseException | None = None
        self.overruns = 0
        self.on_reset: list[Callable[[], None]] = []
        # Called from the physics thread after every tick, holding the lock.
        self.on_step: list[Callable[[mujoco.MjData], None]] = []
        # Name -> callable returning state published with every snapshot.
        self.snapshot_extras: dict[str, Callable[[], np.ndarray]] = {}
        self._pause_requested = threading.Event()
        self._idle = threading.Event()

    @property
    def lock(self) -> threading.RLock:
        """Held while the world steps or resets; take it to change the model."""
        return self._lock

    # -- state ----------------------------------------------------------------
    def reset(
        self,
        qpos: np.ndarray | None = None,
        mocap: Mapping[str, tuple] | None = None,
        *,
        keep_targets: bool = False,
    ) -> None:
        """Restore ``qpos`` (default: the world's home) with arms holding it.

        With ``keep_targets`` the arms keep their pending commands, so a
        running teleoperation continues smoothly while objects move.
        """
        with self._lock:
            mujoco.mj_resetData(self.model, self.data)
            self.data.qpos[:] = self.world.home_qpos if qpos is None else qpos
            self._gripper_target.clear()
            self._delay_lines.clear()
            if mocap is None:
                mocap = self.world.home_mocap
            for name, (pos, quat_wxyz) in mocap.items():
                slot = self.model.body_mocapid[self.world.objects[name]]
                self.data.mocap_pos[slot], self.data.mocap_quat[slot] = pos, quat_wxyz
            settle = float(self.world.task.effective_physics()["settle_s"])
            for side, idx in self.world.arms.items():
                port = self.ports[side]
                q = self._normalized(idx)
                with port.lock:
                    if keep_targets:
                        q = port.target.copy()
                    else:
                        port.target = q.copy()
                self._write_ctrl(idx, q)
            mujoco.mj_forward(self.model, self.data)
            if settle > 0:
                # Arms hold their targets while objects come to rest; the
                # clock restarts so episodes still begin at time zero.
                mujoco.mj_step(
                    self.model, self.data, nstep=round(settle / self.model.opt.timestep)
                )
                self.data.time = 0.0
            self._publish()
        for callback in self.on_reset:
            callback()

    def _normalized(self, idx) -> np.ndarray:
        q = self.data.qpos[idx.qpos[:7]].copy()
        q[6] = (q[6] - idx.finger_closed) / idx.finger_travel
        return q

    def _write_ctrl(self, idx, target: np.ndarray) -> None:
        limits = self.model.jnt_range[idx.joints[:6]]
        native = np.empty(7)
        native[:6] = np.clip(target[:6], limits[:, 0], limits[:, 1])
        native[6] = idx.finger_closed + np.clip(target[6], 0.0, 1.0) * idx.finger_travel
        if self.gripper_drive == "force_limited":
            # The servo target moves toward the command at the station's speed.
            side = next(s for s, i in self.world.arms.items() if i is idx)
            current = self._gripper_target.get(side, float(self.data.qpos[idx.qpos[6]]))
            step = self.gripper_max_speed * idx.finger_travel * self.control_dt
            native[6] = current + np.clip(native[6] - current, -step, step)
            self._gripper_target[side] = float(native[6])
        ranges = self.model.actuator_ctrlrange[idx.actuators]
        limited = self.model.actuator_ctrllimited[idx.actuators].astype(bool)
        self.data.ctrl[idx.actuators] = np.where(
            limited, np.clip(native, ranges[:, 0], ranges[:, 1]), native
        )

    def _apply_gains(self, side, idx) -> None:
        port = self.ports[side]
        with port.lock:
            pending, port._pending_gains = port._pending_gains, None
        if pending is None:
            return
        kp, kd = pending
        acts = idx.actuators[:6]
        # Same units as the station's motor PD: N m/rad and N m s/rad.
        self.model.actuator_gainprm[acts, 0] = kp[:6]
        self.model.actuator_biasprm[acts, 1] = -kp[:6]
        self.model.actuator_biasprm[acts, 2] = -kd[:6]
        if len(kp) == 7:
            # The sim gripper keeps its own tuned drive; zero gain means limp,
            # as when the station puts the arm into gravity compensation.
            g_kp, g_kd = port.default_gripper_gains if kp[6] > 0 else (0.0, 0.0)
            a = idx.actuators[6]
            self.model.actuator_gainprm[a, 0] = g_kp
            self.model.actuator_biasprm[a, 1] = -g_kp
            self.model.actuator_biasprm[a, 2] = -g_kd
            port.gripper_enabled = kp[6] > 0
        with port.lock:
            port.kp, port.kd = kp[:6].copy(), kd[:6].copy()

    def _publish(self) -> None:
        for side, idx in self.world.arms.items():
            vel = self.data.qvel[idx.dofs[:7]].copy()
            vel[6] /= idx.finger_travel
            force = self.data.qfrc_actuator[idx.dofs]
            eff = force[:7].copy()
            eff[6] = idx.finger_travel * (force[6] - force[7])
            port = self.ports[side]
            with port.lock:
                port.pos, port.vel, port.eff = self._normalized(idx), vel, eff
        self._seq += 1
        snapshot = Snapshot(
            self._seq,
            float(self.data.time),
            time.time_ns(),
            self.data.qpos.copy(),
            self.data.mocap_pos.copy(),
            self.data.mocap_quat.copy(),
            {name: get() for name, get in self.snapshot_extras.items()},
        )
        with self._snapshot_event:
            self._snapshot = snapshot
            self._snapshot_event.notify_all()

    def step(self) -> None:
        """Advance one control tick (thread-safe; the realtime thread calls this)."""
        with self._lock:
            for side, idx in self.world.arms.items():
                self._apply_gains(side, idx)
                with self.ports[side].lock:
                    target = self.ports[side].target.copy()
                if self.command_delay:
                    # The follower acts on the command of command_delay ticks ago.
                    line = self._delay_lines.setdefault(
                        side,
                        deque(
                            [target] * self.command_delay, maxlen=self.command_delay + 1
                        ),
                    )
                    line.append(target)
                    target = line[0]
                self._write_ctrl(idx, target)
            mujoco.mj_step(self.model, self.data, nstep=self.substeps)
            bad = [w.name for w in _INVALID if self.data.warning[w].number]
            if bad or not np.isfinite(self.data.qpos).all():
                raise RuntimeError(
                    f"MuJoCo reported {bad or 'nonfinite state'}; reset the scene"
                )
            self._publish()
            for callback in list(self.on_step):
                callback(self.data)

    def snapshot(
        self, *, newer_than: int = 0, timeout: float | None = None
    ) -> Snapshot | None:
        """Latest snapshot; with ``newer_than``, wait for a newer one."""
        with self._snapshot_event:
            if newer_than:
                self._snapshot_event.wait_for(
                    lambda: (
                        self._snapshot is not None and self._snapshot.seq > newer_than
                    ),
                    timeout=timeout,
                )
            return self._snapshot

    # -- pausing -------------------------------------------------------------------
    @property
    def paused(self) -> bool:
        return self._pause_requested.is_set()

    def pause(self, timeout: float = 5.0) -> Snapshot:
        """Stop between ticks and return the state the world is frozen in."""
        self._pause_requested.set()
        running = self._thread is not None and self._thread.is_alive()
        if running and not self._idle.wait(timeout):
            raise TimeoutError("The physics thread did not pause")
        with self._lock:  # no tick or reset in progress
            return self.snapshot()

    def resume(self) -> None:
        self._pause_requested.clear()

    # -- realtime thread ---------------------------------------------------------
    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, name="sim-physics", daemon=True
        )
        self._thread.start()

    def _run(self) -> None:
        deadline = time.monotonic()
        try:
            while not self._stop.is_set():
                if self._pause_requested.is_set():
                    self._idle.set()
                    while self._pause_requested.is_set() and not self._stop.is_set():
                        self._stop.wait(0.002)
                    self._idle.clear()
                    deadline = time.monotonic()
                    continue
                self.step()
                if not self.realtime:
                    continue
                deadline += self.control_dt
                delay = deadline - time.monotonic()
                if delay > 0:
                    self._stop.wait(delay)
                elif delay < -0.1:
                    # Fell far behind (e.g. a debugger pause): resume from now
                    # instead of fast-forwarding through the backlog.
                    self.overruns += 1
                    deadline = time.monotonic()
        except BaseException as error:  # surfaced through SimBackend.check()
            self.error = error

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        self._thread = None
