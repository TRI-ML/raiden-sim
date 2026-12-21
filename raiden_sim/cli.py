"""``raiden-sim``: the sim station, released policies, tasks, assets and re-rendering.

Data collection itself uses Raiden's commands with ``--sim``::

    rd teleop --sim --sim-task hang_mugs --control spacemouse ...

``raiden-sim station`` keeps one simulated station running, with its 3D view;
``rd ... --sim`` commands started meanwhile attach to it.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path


def _tasks(args) -> None:
    from raiden_sim.taskspec import list_tasks, load_task

    for name in list_tasks():
        task = load_task(name)
        serves = (
            f"  (station task: {', '.join(task.station_tasks)})"
            if task.station_tasks
            else ""
        )
        print(f"{name:14s} {task.description.strip()}{serves}")


def _fetch(args) -> None:
    from raiden_sim.assets import REPO_ID, REVISION, open_bundle

    bundle = open_bundle(args.assets, None)
    for kind in ("robots", "stations", "objects"):
        for entry in sorted(
            {
                k.split("/")[1]
                for k in bundle.manifest["files"]
                if k.startswith(kind + "/")
            }
        ):
            bundle.component(kind, entry)
    for relative in sorted(bundle.manifest["files"]):
        if relative.startswith("ic_banks/"):
            bundle.file(relative)
    print(
        f"{REPO_ID}@{REVISION}: {len(bundle.manifest['files'])} files verified in {bundle.root}"
    )


def _check(args) -> None:
    import cv2

    from raiden_sim.backend import SimBackend

    backend = SimBackend(
        {
            "task": args.task,
            "viewer": "false",
            "config_dir": str(Path(args.output) / "config"),
            **({"assets": args.assets} if args.assets else {}),
        }
    )
    try:
        time.sleep(1.0)
        out = Path(args.output)
        out.mkdir(parents=True, exist_ok=True)
        for name in backend.world.cameras:
            camera = backend.make_camera(
                name=name, camera_type="sim", serial=None, fps=30
            )
            camera.open()
            if not camera.grab():
                raise RuntimeError(f"{name}: no frame")
            cv2.imwrite(str(out / f"{name}.png"), camera.get_frame().color)
            camera.close()
        print(
            f"physics ok ({backend.physics.overruns} overruns), camera render "
            f"{backend.renderer.render_ms:.1f} ms for {len(backend.world.cameras)} cameras"
        )
        print(f"camera images in {out}")
    finally:
        backend.close()


def _blender_setup(args) -> None:
    from raiden_sim.render.blender import setup_environment

    python = setup_environment(Path(args.path))
    print(f"Blender Python ready: {python}  (--sim-blender-python {python})")


def _blender_options(args) -> dict:
    return {
        "python": args.blender_python,
        "samples": args.samples,
        "device": args.device,
        "room": args.room,
    }


def _rerender(args) -> None:
    from raiden_sim.render.rerender import rerender_episode

    frames = rerender_episode(
        Path(args.episode),
        cameras=args.cameras,
        assets=args.assets,
        blender=_blender_options(args),
    )
    print(f"re-rendered {sum(frames.values())} frames: {frames}")


def _add_blender_flags(parser) -> None:
    parser.add_argument(
        "--blender-python", help="Python with bpy (default: blender-setup's)"
    )
    parser.add_argument(
        "--samples", type=int, help="Cycles samples (default: the station profile's)"
    )
    parser.add_argument("--device", default="auto", choices=("auto", "gpu", "cpu"))
    parser.add_argument("--room", help="Room folder to render around the station")
    parser.add_argument("--assets", help="Local asset bundle directory")


def _station(args) -> None:
    from raiden_sim.live.app import run_station

    options = {
        "task": args.task,
        "seed": args.seed,
        "assets": args.assets,
        "robot": args.robot,
        "camera_size": args.camera_size,
        "fps": args.fps,
        "depth": "true" if args.depth else None,
        "renderer": args.renderer,
        "shadows": args.shadows,
        "config_dir": args.config_dir,
        "markers": "false" if args.no_markers else "true",
    }
    options = {k: str(v) for k, v in options.items() if v is not None}
    run_station(options, host=args.host, port=args.port, data_dir=args.data_dir)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        prog="raiden-sim", description=__doc__.splitlines()[0]
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("tasks", help="List simulation tasks").set_defaults(run=_tasks)
    fetch = sub.add_parser("fetch", help="Download and verify the pinned asset bundle")
    fetch.add_argument("--assets", help="Verify a local bundle instead")
    fetch.set_defaults(run=_fetch)
    check = sub.add_parser(
        "check", help="Build a task, render every camera, report timing"
    )
    check.add_argument("--task", default="hang_mugs")
    check.add_argument("--assets", help="Local asset bundle directory")
    check.add_argument("--output", default="sim_check")
    check.set_defaults(run=_check)
    setup = sub.add_parser(
        "blender-setup", help="Create the Python environment with Blender (bpy)"
    )
    from raiden_sim.render.blender import DEFAULT_ENV

    setup.add_argument("--path", default=str(DEFAULT_ENV))
    setup.set_defaults(run=_blender_setup)
    rerender = sub.add_parser(
        "rerender", help="Re-render a recorded sim episode's cameras in Blender"
    )
    rerender.add_argument("episode", help="Episode directory (with metadata.json)")
    rerender.add_argument("--cameras", nargs="+")
    _add_blender_flags(rerender)
    rerender.set_defaults(run=_rerender)
    station = sub.add_parser(
        "station",
        help="Keep a simulated station running; rd --sim commands attach to it",
    )
    station.add_argument("--task", default="hang_mugs")
    station.add_argument("--seed", type=int, default=0, help="Layout seed (IC index)")
    station.add_argument("--assets", help="Local asset bundle directory")
    station.add_argument("--robot", help="Robot in the bundle (default: the task's)")
    station.add_argument("--camera-size", help="Render size WxH (1280x720)")
    station.add_argument("--fps", type=float, help="Camera rate (30)")
    station.add_argument("--depth", action="store_true", help="Also render depth")
    station.add_argument(
        "--renderer", choices=("mujoco", "filament", "blender"), help="(mujoco)"
    )
    station.add_argument("--shadows", choices=("auto", "true", "false"))
    station.add_argument(
        "--config-dir", help="Sim configuration (~/.config/raiden/sim)"
    )
    station.add_argument("--host", default="127.0.0.1", help="3D view address")
    station.add_argument("--port", type=int, default=8090, help="3D view port")
    station.add_argument(
        "--data-dir", help="Where the panel's commands record (./data)"
    )
    station.add_argument(
        "--no-markers",
        action="store_true",
        help="Leave the base boards' ArUco grids off (rd calibrate needs them)",
    )
    station.set_defaults(run=_station)
    from raiden_sim.policy import add_parser as _add_policy

    _add_policy(sub)
    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    sys.exit(main())
