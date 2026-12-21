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


def _run(args) -> None:
    if not args.task:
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
        "--config-dir",
        help="The running station's --config-dir (~/.config/raiden/sim), without --task",
    )
    p.set_defaults(run=_run)
