"""Render recorded sim episodes again, from their saved states.

Sim recordings store the simulation state with every camera frame, so an
episode can be rendered afterwards with any renderer, at any quality, without
simulating again. The world is rebuilt from
the provenance the recording carries (task, robot, asset bundle, layout seed),
and mismatches with the current task or assets are reported.

``raiden-sim rerender <episode>`` replaces each ``<camera>.simcam/color.mp4``
with a Blender rendering of the same states, keeping the original as
``color.mujoco.mp4``; ``rd convert`` then reads it as usual.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import cv2
import mujoco
import numpy as np

from raiden_sim.assets import open_bundle
from raiden_sim.taskspec import load_task
from raiden_sim.world.core import World, build_task_world


def rebuild_world(
    provenance: Mapping[str, Any],
    *,
    camera_size: tuple[int, int] | None = None,
    assets: str | None = None,
) -> tuple[World, Any]:
    """The world a recording was made in, from its ``hardware`` provenance."""
    if provenance.get("backend") != "sim":
        raise ValueError("Not a raiden-sim recording (no sim hardware provenance)")
    task = load_task(provenance["task"]["name"])
    if task.sha256 != provenance["task"]["sha256"]:
        warnings.warn(
            f"Task {task.name} changed since this recording "
            f"({provenance['task']['sha256'][:12]} -> {task.sha256[:12]})",
            stacklevel=2,
        )
    robot = provenance["robot"]["id"]
    components = [("robots", robot), ("stations", task.station)] + [
        ("objects", a) for a in task.asset_ids()
    ]
    bundle = open_bundle(assets, components)
    recorded = provenance.get("assets", {}).get("manifest_sha256")
    if recorded and recorded != bundle.manifest_sha256:
        warnings.warn(
            f"Recorded with assets {provenance['assets'].get('version')} "
            f"(manifest {recorded[:12]}); rendering with {bundle.version} "
            f"({bundle.manifest_sha256[:12]})",
            stacklevel=2,
        )
    for kind, key in (("robots", "robot"), ("stations", "station")):
        entry = provenance.get(key, {})
        if entry.get("sha256") and entry["sha256"] != bundle.component_sha256(
            kind, entry["id"]
        ):
            warnings.warn(
                f"The {key} component {entry['id']} differs from the recording",
                stacklevel=2,
            )
    world = build_task_world(task, bundle, camera_size=camera_size, robot=robot)
    if len(world.home_qpos) != world.model.nq:
        raise ValueError("Rebuilt model does not match")
    recorded_model = provenance.get("model_sha256")
    if recorded_model and recorded_model != world.provenance["model_sha256"]:
        warnings.warn(
            f"The compiled model differs from the recording's "
            f"({recorded_model[:12]} -> {world.provenance['model_sha256'][:12]}): "
            "states replay, physics would not",
            stacklevel=2,
        )
    return world, bundle


def _blender(world: World, bundle, cameras, options: Mapping[str, Any]):
    """A BlenderRenderer and its ``render(data, names)``, in the options' room if any."""
    from raiden_sim.render.blender import BlenderRenderer
    from raiden_sim.render.splat import SplatRoom, render_in_room

    room = SplatRoom(options["room"]) if options.get("room") else None
    renderer = BlenderRenderer(
        world.model,
        {name: world.cameras[name] for name in cameras},
        bundle=bundle,
        robot=world.provenance["robot"]["id"],
        station=world.task.station,
        left_base_body=world.arms["left"].base_body,
        python=options.get("python"),
        samples=options.get("samples"),
        device=options.get("device", "auto"),
        layers=room is not None,
        floor_z=room.floor_z if room else None,
    )
    if room is None:
        return renderer, renderer.render
    return renderer, lambda data, names: render_in_room(renderer, room, data, names)


class VideoWriter:
    """H.264 through ffmpeg when available (plays in browsers), else MPEG-4 Part 2."""

    def __init__(self, path: Path, fps: float, size: tuple[int, int]):
        self.path, self.size = Path(path), size
        self._process = None
        self._writer = None
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            self._process = subprocess.Popen(
                [
                    ffmpeg, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                    "-s", f"{size[0]}x{size[1]}", "-r", f"{fps:g}", "-i", "-",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                    "-movflags", "+faststart", str(self.path),
                ],
                stdin=subprocess.PIPE,
            )  # fmt: skip
        else:
            self._writer = cv2.VideoWriter(
                str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size
            )
            if not self._writer.isOpened():
                raise RuntimeError(f"Cannot write {self.path}")

    def write(self, image: np.ndarray) -> None:
        if image.shape[1::-1] != self.size:
            raise ValueError(f"Frame size {image.shape[1::-1]} != {self.size}")
        if self._process is not None:
            self._process.stdin.write(np.ascontiguousarray(image).tobytes())
        else:
            self._writer.write(image)

    def close(self) -> None:
        if self._process is not None:
            self._process.stdin.close()
            if self._process.wait() != 0:
                raise RuntimeError(f"ffmpeg failed writing {self.path}")
        else:
            self._writer.release()


def rerender_episode(
    episode: Path,
    *,
    cameras: Sequence[str] | None = None,
    assets: str | None = None,
    blender: Mapping[str, Any] | None = None,
    progress=print,
) -> dict[str, Any]:
    """Re-render an episode's ``.simcam`` recordings in Blender, in place."""
    episode = Path(episode)
    metadata = json.loads((episode / "metadata.json").read_text())
    provenance = metadata.get("hardware") or {}
    recordings = {
        p.name.removesuffix(".simcam"): p for p in sorted(episode.rglob("*.simcam"))
    }
    if not recordings:
        raise FileNotFoundError(f"No .simcam recordings under {episode}")
    selected = list(cameras or recordings)
    sizes = {
        name: (info["width"], info["height"])
        for name in selected
        for info in [json.loads((recordings[name] / "camera.json").read_text())]
    }
    if len(set(sizes.values())) != 1:
        raise ValueError("Cameras recorded at different sizes")
    world, bundle = rebuild_world(
        provenance, camera_size=next(iter(sizes.values())), assets=assets
    )
    data = mujoco.MjData(world.model)
    summary = {}
    renderer, render = _blender(world, bundle, selected, blender or {})
    with renderer:
        for name in selected:
            path = recordings[name]
            info = json.loads((path / "camera.json").read_text())
            states = np.load(path / "qpos.npy")
            original = path / "color.mujoco.mp4"
            if not original.exists():
                (path / "color.mp4").rename(original)
            writer = VideoWriter(path / "color.mp4", info["fps"], sizes[name])
            try:
                for index, qpos in enumerate(states):
                    data.qpos[:] = qpos
                    mujoco.mj_kinematics(world.model, data)
                    if world.model.nflex:
                        mujoco.mj_flex(world.model, data)
                    mujoco.mj_camlight(world.model, data)
                    writer.write(render(data, [name])[name])
                    if progress and index % 50 == 0:
                        progress(
                            f"{name}: frame {index + 1}/{len(states)} ({renderer.render_ms:.0f} ms)"
                        )
            finally:
                writer.close()
            info["renderer"] = {
                "name": "blender",
                "blender": renderer.info["blender"],
                "device": renderer.info["device"],
                "profile": renderer.profile.get("source"),
                "samples": (blender or {}).get("samples")
                or renderer.profile["cycles"]["samples"],
                "room": (blender or {}).get("room"),
                "original": "color.mujoco.mp4",
            }
            (path / "camera.json").write_text(json.dumps(info, indent=2) + "\n")
            summary[name] = len(states)
    return summary
