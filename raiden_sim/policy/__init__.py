"""Released Raiden models driving the simulated station.

``raiden-sim policy --model MODEL --server HOST:PORT --task TASK`` runs the
task's initial conditions on a station of its own, as the models were
evaluated (:mod:`raiden_sim.policy.episode`); without ``--task`` the model
drives the running ``raiden-sim station`` (:mod:`raiden_sim.policy.station`).
The models are served with their own code (:mod:`raiden_sim.policy.clients`);
both modes play their plans with the stations' executor
(:mod:`raiden_sim.policy.executor`).
"""

from __future__ import annotations

import sys

from raiden_sim.policy.clients import MODELS


def _bump_spec(text):
    import argparse

    from raiden_sim.policy.camera_noise import sample_ego_bump

    try:
        values = tuple(float(v) for v in text.split(","))
        if len(values) != 2:
            raise ValueError("expected two values")
        sample_ego_bump("validation", 0, *values)
        return values
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "Expected nonnegative finite translation_mm,rotation_std_deg"
        ) from error


def _run(args) -> None:
    if not args.task:
        if args.ego_bump is not None:
            raise SystemExit("--ego-bump requires --task (an isolated simulation)")
        from raiden_sim.policy.station import run

        sys.exit(
            run(
                args.model,
                args.server,
                prompt=args.prompt,
                seconds=args.seconds,
                config_dir=args.config_dir,
            )
        )
    from pathlib import Path

    from raiden_sim.policy.episode import Episode, parse_ics

    episode = Episode(
        args.task,
        args.model,
        args.server,
        ood=args.ood,
        renderer=args.renderer,
        video=not args.no_video,
        prompt=args.prompt,
        assets=args.assets,
        ego_bump=args.ego_bump,
        ego_bump_distribution=args.ego_bump_distribution,
    )
    out = Path(args.out)
    try:
        for ic in parse_ics(args.ic):
            result = episode.run(ic, out, seconds=args.seconds or None)
            keys = ("task", "bank", "ic", "demo", "sim_s", "wall_s", "queries")
            line = "  ".join(f"{k} {result[k]}" for k in keys)
            stopped = result["estop"] or result["error"]
            print(f"[policy] {line}" + (f"  stopped: {stopped}" if stopped else ""))
    finally:
        episode.close()


def add_parser(sub) -> None:
    p = sub.add_parser(
        "policy",
        help="A served model runs a task (--task) or drives the running station",
    )
    p.add_argument("--model", choices=list(MODELS), default="pi05")
    p.add_argument("--server", default="localhost:8000", help="host:port of the model")
    p.add_argument(
        "--task", help="Station task, e.g. ToastBread (default: the station)"
    )
    p.add_argument("--ic", default="0", help="Initial conditions, e.g. 0-4 or 3,7")
    p.add_argument("--ood", action="store_true", help="From the task's OOD bank")
    p.add_argument(
        "--renderer",
        choices=("blender", "filament", "mujoco"),
        default="blender",
        help="blender: the evaluations' look and room; the others are faster",
    )
    p.add_argument("--out", default="policy_runs", help="Videos and traces")
    p.add_argument("--no-video", action="store_true")
    p.add_argument("--seconds", type=float, default=0.0, help="Episode length")
    p.add_argument("--prompt", help="Instead of the task's prompt")
    p.add_argument("--assets", help="Local asset bundle directory")
    p.add_argument(
        "--ego-bump",
        type=_bump_spec,
        metavar="MM,DEG",
        help="Move the ego camera per task/IC; reported calibration stays nominal",
    )
    p.add_argument(
        "--ego-bump-distribution",
        choices=("gauss", "fixed-radius"),
        default="gauss",
        help="gauss: MM is per-axis std; fixed-radius: MM is translation length. "
        "DEG is rotation std in both cases",
    )
    p.add_argument(
        "--config-dir",
        help="The running station's --config-dir (~/.config/raiden/sim), without --task",
    )
    p.set_defaults(run=_run)
