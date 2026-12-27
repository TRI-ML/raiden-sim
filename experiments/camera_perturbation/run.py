"""Plan or run independent camera-noise episodes using the current simulator.

The frozen data are historical results. New episodes use the installed simulator
and asset bundle; they do not recreate the historical runtime or agent service.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
MODELS = {
    "pi05": "pi05",
    "foundry": "foundry",
    "flexpi": "flexpi",
    "flexpi_rgb": "flexpi",
    "cosmos3": "cosmos3",
}


def jobs(method, task=None, condition=None):
    """Return selected ICs and their fixed treatment, independently of outcomes."""
    noise = json.loads((ROOT / "noise_manifest.json").read_text())
    radii = {(r["task"], r["seed"]): r["radius_mm"] for r in noise}
    cohort = json.loads((ROOT / "cohort.json").read_text())
    rows = []
    for cell in cohort["cells"]:
        if cell["method"] != method or (task and cell["task"] != task):
            continue
        for seed in cell["seeds"]:
            for arm in ("iid", "ood_camera"):
                if condition and condition != arm:
                    continue
                rows.append(
                    dict(
                        method=method,
                        task=cell["task"],
                        seed=seed,
                        condition=arm,
                        radius_mm=radii[cell["task"], seed],
                    )
                )
    if not rows:
        raise ValueError("No selected episodes match the filters")
    return rows


def verify():
    """Check pairing, sample counts and recorded noise draws without a renderer."""
    import numpy as np

    from raiden_sim.policy.camera_noise import sample_ego_bump

    cohort = json.loads((ROOT / "cohort.json").read_text())
    with (ROOT / "plotting/episodes.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    expected = {
        (c["method"], c["task"], arm, seed)
        for c in cohort["cells"]
        for arm in ("iid", "ood_camera")
        for seed in c["seeds"]
    }
    actual = {(r["method"], r["task"], r["condition"], int(r["seed"])) for r in rows}
    if len(rows) != 1960 or expected != actual or len(actual) != len(rows):
        raise ValueError("Expected all 1,960 selected episodes, exactly once")
    for cell in cohort["cells"]:
        if len(cell["seeds"]) != 35 or len(set(cell["seeds"])) != 35:
            raise ValueError("Every task/policy must contain 35 distinct ICs")
        if cell["method"] in cohort["reference_matched_methods"]:
            if cell["seeds"] != cohort["reference_seeds_by_task"][cell["task"]]:
                raise ValueError("Reference ICs differ")
    noise = json.loads((ROOT / "noise_manifest.json").read_text())
    assignments = {(r["task"], r["seed"]): r["radius_mm"] for r in noise}
    for row in rows:
        if assignments[row["task"], int(row["seed"])] != int(row["assigned_radius_mm"]):
            raise ValueError("An episode has the wrong assigned radius")
        if int(row["full_rubric"]) != int(float(row["progress"]) == 1.0):
            raise ValueError("Success is not full rubric completion")
    for row in noise:
        rng, t, axis, angle = sample_ego_bump(
            row["task"], row["seed"], row["radius_mm"], 7.5, "fixed-radius"
        )
        if rng != row["rng_seed"]:
            raise ValueError("Changed task/IC random draw")
        np.testing.assert_allclose(
            t * 1000, row["translation_left_base_mm"], rtol=0, atol=1e-10
        )
        np.testing.assert_allclose(
            axis, row["rotation_axis_camera"], rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(angle, row["signed_angle_deg"], rtol=0, atol=1e-12)
    return dict(
        episodes=len(rows),
        cells=len(cohort["cells"]) * 2,
        n_per_cell=35,
        n_per_policy_per_arm=140,
        camera_assignments=len(noise),
    )


def command(job, args, output):
    cmd = [
        sys.executable,
        "-m",
        "raiden_sim.cli",
        "policy",
        "--model",
        MODELS[job["method"]],
        "--server",
        args.server,
        "--task",
        job["task"],
        "--ic",
        str(job["seed"]),
        "--renderer",
        args.renderer,
        "--out",
        str(output),
    ]
    if args.assets:
        cmd += ["--assets", args.assets]
    if args.seconds is not None:
        cmd += ["--seconds", str(args.seconds)]
    if job["condition"] == "ood_camera":
        cmd += [
            "--ego-bump",
            f"{job['radius_mm']},7.5",
            "--ego-bump-distribution",
            "fixed-radius",
        ]
    return cmd


def execute(job, args):
    out = (
        args.output.resolve()
        / job["method"]
        / job["condition"]
        / job["task"]
        / f"ic_{job['seed']:03d}"
    )
    # Never overwrite a previous result or share an IC directory between workers.
    out.mkdir(parents=True, exist_ok=False)
    cmd = command(job, args, out)
    receipt = dict(job=job, command=cmd, provenance=args.provenance, status="running")
    path = out / "launch.json"
    path.write_text(json.dumps(receipt, indent=2) + "\n")
    try:
        with (out / "worker.log").open("w") as log:
            proc = subprocess.Popen(
                cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
            )
            try:
                code = proc.wait(timeout=args.timeout)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                raise
        result = json.loads(
            (out / f"{job['task']}_id_{job['seed']:02d}.json").read_text()
        )
        if code or result.get("error"):
            raise RuntimeError(result.get("error") or f"exit={code}")
        if result["seed"] != job["seed"]:
            raise RuntimeError("This asset bank uses different IC seed mappings")
        bump = result.get("camera_perturbation")
        if job["condition"] == "ood_camera":
            if not bump or bump["t_mm"] != job["radius_mm"] or bump["recalibrated"]:
                raise RuntimeError("Missing or incorrect perturbation receipt")
        elif bump:
            raise RuntimeError("Unexpected perturbation in nominal control")
        receipt["status"] = "complete"
    except Exception as error:
        receipt.update(status="error", error=str(error))
    path.write_text(json.dumps(receipt, indent=2) + "\n")
    return dict(job=job, status=receipt["status"], output=str(out))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    p.add_argument(
        "--method", choices=[*MODELS, "aspire62_low", "aspire62_high"], default="pi05"
    )
    p.add_argument("--task")
    p.add_argument("--condition", choices=["iid", "ood_camera"])
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--shard-count", type=int, default=1)
    p.add_argument(
        "--execute", action="store_true", help="Otherwise print the plan only"
    )
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--server", default="localhost:8000")
    p.add_argument("--assets")
    p.add_argument(
        "--renderer", choices=["blender", "filament", "mujoco"], default="blender"
    )
    p.add_argument(
        "--seconds", type=float, help="Short smoke runs; do not pool with full runs"
    )
    p.add_argument("--timeout", type=float, default=48600)
    p.add_argument("--output", type=Path, default=ROOT / "runs")
    args = p.parse_args()
    verification = verify()
    if args.verify:
        print(json.dumps(verification))
        return
    if (
        args.workers < 1
        or args.timeout <= 0
        or not math.isfinite(args.timeout)
        or (
            args.seconds is not None
            and (args.seconds <= 0 or not math.isfinite(args.seconds))
        )
        or not 0 <= args.shard_index < args.shard_count
    ):
        p.error(
            "Positive finite workers/timeout/duration and 0 <= shard-index < shard-count required"
        )
    selected = jobs(args.method, args.task, args.condition)[
        args.shard_index :: args.shard_count
    ]
    if not args.execute:
        for job in selected:
            print(json.dumps(job))
        return
    if args.method not in MODELS:
        p.error(
            "ASPIRE execution requires its external agent runtime; export the plan without --execute"
        )
    from raiden_sim.assets import open_bundle
    from raiden_sim.policy import camera_noise, episode

    bundle = open_bundle(args.assets)
    args.provenance = dict(
        runtime="current simulator; not the historical evaluation runtime",
        versions={
            name: importlib.metadata.version(name)
            for name in ("raiden-sim", "mujoco", "numpy")
        },
        assets_manifest_sha256=bundle.manifest_sha256,
        code_sha256={
            Path(m.__file__).name: hashlib.sha256(
                Path(m.__file__).read_bytes()
            ).hexdigest()
            for m in (camera_noise, episode)
        },
    )
    if args.method in ("flexpi", "flexpi_rgb"):
        from raiden_sim.policy.clients import FlexPi

        client = FlexPi(args.server)
        try:
            if client.needs_depth != (args.method == "flexpi"):
                p.error(
                    "Flex-pi server depth contract does not match the selected variant"
                )
        finally:
            client.close()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        outcomes = list(pool.map(lambda job: execute(job, args), selected))
    for outcome in outcomes:
        print(json.dumps(outcome))
    if any(r["status"] != "complete" for r in outcomes):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
