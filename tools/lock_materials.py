"""Record the physics hash of every material version in materials/LOCK.json.

A locked material version is released: recordings may name it, so its physics
(model, asset and parameters; ``raiden_sim.world.materials.physics_sha256``)
must never change, while its notes may be reworded (tests/test_materials.py
fails if the physics changes). Refit a material by adding ``v<k+1>.yaml`` and
pinning the new version in its tasks; then run::

    python tools/lock_materials.py            # add new versions to the lock
    python tools/lock_materials.py --check    # what CI checks

Changing an already locked hash needs ``--relock name/vK`` and a reason: only
for a version no recording has used yet. A deleted version leaves the lock
with ``--unlock name/vK``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "raiden_sim" / "materials"
sys.path.insert(0, str(REPO))

import yaml  # noqa: E402

from raiden_sim.world.materials import physics_sha256  # noqa: E402


def current() -> dict[str, str]:
    return {
        f"{path.parent.name}/{path.stem}": physics_sha256(
            yaml.safe_load(path.read_text())
        )
        for path in sorted(ROOT.glob("*/v*.yaml"))
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--relock", action="append", default=[])
    parser.add_argument("--unlock", action="append", default=[])
    args = parser.parse_args()
    lock_path = ROOT / "LOCK.json"
    lock = json.loads(lock_path.read_text())["materials"] if lock_path.is_file() else {}
    files = current()
    changed = sorted(r for r in lock if r in files and files[r] != lock[r])
    missing = sorted(r for r in lock if r not in files)
    new = sorted(r for r in files if r not in lock)
    problems = [
        f"{r}: physics changed since it was locked"
        for r in changed
        if r not in args.relock
    ]
    problems += [f"{r}: locked but deleted" for r in missing if r not in args.unlock]
    if args.check:
        problems += [f"{r}: not locked (run tools/lock_materials.py)" for r in new]
        print("\n".join(problems) or "materials match LOCK.json")
        return 1 if problems else 0
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 1
    lock.update({r: files[r] for r in [*new, *args.relock]})
    for r in args.unlock:
        lock.pop(r, None)
    document = {
        "schema": "raiden_sim.material_lock/2",
        "note": "Released material versions, by the SHA-256 of their physics "
        "(model, asset, params); never change a locked version's physics, add a new version.",
        "materials": dict(sorted(lock.items())),
    }
    lock_path.write_text(json.dumps(document, indent=2) + "\n")
    print(f"locked {len(new)} new: {', '.join(new) or '-'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
