"""A simulated YAM follower with the i2rt ``Robot`` methods Raiden calls."""

from __future__ import annotations

from typing import Any

import numpy as np

from raiden_sim.physics import ArmPort

_ARM = 6
#: The station's follower PD gains (Raiden's ``raiden.robot.controller``
#: FOLLOWER_KP / FOLLOWER_KD): joints 1-6, then the gripper.
FOLLOWER_KP = np.array([80.0, 80.0, 80.0, 40.0, 10.0, 10.0, 20.0])
FOLLOWER_KD = np.array([5.0, 5.0, 5.0, 1.5, 1.5, 1.5, 0.5])


def set_arm_qpos(world, qpos: np.ndarray, side: str, q7) -> None:
    """Put one arm's joints and both fingers in ``qpos`` at a 7-vector (gripper 1 open, 0 closed)."""
    idx = world.arms[side]
    qpos[idx.qpos[:6]] = q7[:6]
    left = world.model.joint(f"{side}/left_finger")
    right = world.model.joint(f"{side}/right_finger")
    travel = np.clip(q7[6], 0, 1) * idx.finger_travel
    # Mirrored fingers, as the home pose has them: left opens up its range,
    # right down its range.
    qpos[left.qposadr[0]] = left.range[0] + travel
    qpos[right.qposadr[0]] = right.range[1] - travel


class SimArm:
    """Drop-in for an i2rt follower (6 arm joints + normalized gripper).

    Commands are position targets, as the station sends. Gains passed to
    :meth:`update_kp_kd` drive the arm's MuJoCo position actuators in the same
    units as the real motors' PD loop (N m/rad, N m s/rad). Observations use
    i2rt's keys, so the recorder and policy server read them unchanged.
    """

    def __init__(
        self, port: ArmPort, *, joint_limits: np.ndarray, info: dict[str, Any]
    ):
        self._port = port
        self._limits = np.asarray(joint_limits, dtype=float)
        self._info = info
        self.closed = False

    # i2rt Robot protocol --------------------------------------------------------
    def num_dofs(self) -> int:
        return 7

    def get_joint_pos(self) -> np.ndarray:
        return self._port.measured()[0]

    def get_joint_state(self) -> dict[str, np.ndarray]:
        pos, vel, _ = self._port.measured()
        return {"pos": pos, "vel": vel}

    def command_joint_pos(self, joint_pos: np.ndarray) -> None:
        if not self.closed:
            self._port.command(joint_pos)

    def command_joint_state(self, joint_state: dict[str, np.ndarray]) -> None:
        self.command_joint_pos(joint_state["pos"])

    def command_target_vel(self, joint_vel: np.ndarray) -> None:
        raise NotImplementedError("The simulated YAM accepts position targets only")

    def get_observations(self) -> dict[str, np.ndarray]:
        pos, vel, eff = self._port.measured()
        return {
            "joint_pos": pos[:_ARM],
            "joint_vel": vel[:_ARM],
            "joint_eff": eff[:_ARM],
            "gripper_pos": pos[_ARM:],
            "gripper_vel": vel[_ARM:],
            "gripper_eff": eff[_ARM:],
        }

    def get_robot_info(self) -> dict[str, Any]:
        with self._port.lock:
            kp, kd = self._port.kp.copy(), self._port.kd.copy()
        return {**self._info, "joint_limits": self._limits.copy(), "kp": kp, "kd": kd}

    def update_kp_kd(self, kp: np.ndarray, kd: np.ndarray) -> None:
        self._port.set_gains(kp, kd)

    def close(self) -> None:
        """Detach this handle; the simulated arm keeps holding its last target."""
        self.closed = True
