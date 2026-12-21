"""Run one episode through Raiden's own station code on the simulated station.

Usage: python tests/station_episode.py OUTPUT_DIR [ASSET_DIR]
The task is ``hang_mugs`` unless RAIDEN_SIM_EPISODE_TASK names another.
Prints a JSON summary on the last line. Must run in a fresh interpreter: the
backend is activated before any Raiden station module is imported.
"""

import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

out = Path(sys.argv[1])
options = {
    "task": os.environ.get("RAIDEN_SIM_EPISODE_TASK", "hang_mugs"),
    "viewer": "false",
    "config_dir": str(out / "config"),
    "camera_size": "640x360",
    "fps": "15",
    "shadows": "false",
}
if len(sys.argv) > 2:
    options["assets"] = sys.argv[2]

from raiden.hardware import activate  # noqa: E402

from raiden_sim.backend import SimBackend  # noqa: E402

backend = activate(SimBackend(options))

from raiden import _config  # noqa: E402
from raiden.dataset.convert import convert, read_recording  # noqa: E402
from raiden.dataset.reader import Repo  # noqa: E402
from raiden.recorder import (  # noqa: E402
    DemonstrationRecorder,
    load_cameras_from_config,
)
from raiden.robot.controller import RobotController, smooth_move_joints  # noqa: E402

summary = {
    "config_dir": _config.CONFIG_DIR.as_posix(),
    "station": _config.station_name(),
    "s3_raw_stage": _config.S3_RAW_STAGE,
}

controller = RobotController(use_right_leader=False, use_left_leader=False)
controller.check_can_interfaces()
controller.initialize_robots()
controller.move_to_home_positions()
target = np.array([0.3, 0.8, 0.9, -0.3, 0.2, 0.1, 0.4])
for arm in (controller.follower_l, controller.follower_r):
    smooth_move_joints(arm, target, time_interval_s=1.0, steps=50)
time.sleep(1.0)
summary["tracking_error_rad"] = float(
    np.abs(controller.follower_l.get_joint_pos()[:6] - target[:6]).max()
)

cameras = load_cameras_from_config(_config.CAMERA_CONFIG)


class ScriptedInterface:
    name = "scripted"


recording = out / "data" / "raw" / "HangMugs" / "0000"
recorder = DemonstrationRecorder(
    cameras,
    controller,
    recording,
    "HangMugs",
    "Hang the mugs.",
    ScriptedInterface(),
    teacher_name="raiden-sim test",
    camera_config=json.loads(Path(_config.CAMERA_CONFIG).read_text()),
)
recorder.start_recording()
start = np.array([0.3, 0.8, 0.9, -0.3, 0.2, 0.1, 0.4])
stop = np.array([-0.3, 1.2, 1.1, 0.3, -0.2, -0.4, 0.9])
# Play the role of a teleop loop: command both arms at 100 Hz and log each
# command where the station's loops do, for the recorder.
for i in range(201):
    q = start + (stop - start) * i / 200
    for side, arm in (
        ("left", controller.follower_l),
        ("right", controller.follower_r),
    ):
        arm.command_joint_pos(q)
        controller._last_commanded_pos[side] = q.copy()
    time.sleep(0.01)
time.sleep(0.5)
recorder.stop_recording(
    complete=True, status="success"
)  # station shutdown: home + close
shutil.copy(_config.CALIBRATION_FILE, recording / "calibration_results.json")

meta = json.loads((recording / "metadata.json").read_text())
summary["metadata"] = {
    k: meta[k] for k in ("station_name", "robot_frames", "cameras", "status")
}
summary["hardware"] = {
    k: meta["hardware"][k] for k in ("backend", "raiden_sim", "mujoco", "layout_seed")
}
summary["home_error_rad"] = float(
    np.abs(backend.physics.ports["left"].measured()[0][:6]).max()
)

# rd convert: the recording -> a LeRobot dataset, read back without lerobot.
dataset = out / "dataset"
convert([read_recording(recording)], dataset)
summary["converted_files"] = len(list(dataset.rglob("*")))

# Converted wrist-camera extrinsics (Raiden FK + sim hand-eye) vs the sim's true camera.
import mujoco  # noqa: E402

with Repo(dataset).episode(0) as episode:
    summary["episode_frames"] = len(episode)
    # every camera's video, decoded frame by frame
    summary["rgb_frames"] = {
        key: sum(1 for _ in episode.iter_frames(key)) for key in episode.repo.video_keys
    }
sim = recording / "cameras" / "left_wrist_camera.simcam"
qpos = np.load(sim / "qpos.npy")
summary["simcam_frames"] = int(len(qpos))
world = backend.world
data = mujoco.MjData(world.model)
camera = world.cameras["left_wrist_camera"]
errors = []
from raiden_sim.world.station import raiden_grasp_fk  # noqa: E402

fk = raiden_grasp_fk()
calib = json.loads((recording / "calibration_results.json").read_text())
he = calib["cameras"]["left_wrist_camera"]["hand_eye_calibration"]
T_ee_cam = np.eye(4)
T_ee_cam[:3, :3], T_ee_cam[:3, 3] = he["rotation_matrix"], he["translation_vector"]
for q in qpos[:: max(1, len(qpos) // 20)]:
    data.qpos[:] = q
    mujoco.mj_kinematics(world.model, data)
    base = np.eye(4)
    base[:3, :3] = data.xmat[world.arms["left"].base_body].reshape(3, 3)
    base[:3, 3] = data.xpos[world.arms["left"].base_body]
    parent = np.eye(4)
    parent[:3, :3] = data.xmat[world.model.body("left/link_6").id].reshape(3, 3)
    parent[:3, 3] = data.xpos[world.model.body("left/link_6").id]
    truth = np.linalg.inv(base) @ parent @ camera.parent_from_camera
    estimate = fk(q[world.arms["left"].qpos[:6]]) @ T_ee_cam
    errors.append(float(np.linalg.norm(truth[:3, 3] - estimate[:3, 3])))
summary["wrist_extrinsics_error_mm"] = {
    "median": 1000 * float(np.median(errors)),
    "max": 1000 * float(np.max(errors)),
}
for cam in cameras:
    cam.close()
backend.close()
print(json.dumps(summary))
