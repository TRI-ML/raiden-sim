# raiden-sim: guide for coding agents

raiden-sim is a simulated YAM station for [Raiden](https://github.com/TRI-ML/raiden).
It contains **no control, IK or recording code**: it supplies hardware (arms,
cameras, calibration) through Raiden's hardware-backend interface, and Raiden's
own station code runs unchanged with `rd ... --sim`. MuJoCo 4.0 does the physics.

User docs: `docs/guide/` (published as the Simulation section of Raiden's docs).
Contributor workflow: `CONTRIBUTING.md`.

## Commands

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e ".[viewer,dev]"
.venv/bin/raiden-sim fetch                      # pinned asset bundle from Hugging Face
.venv/bin/python -m unittest discover -s tests -t .   # tests needing assets skip without them
RAIDEN_SIM_ASSETS=<bundle dir> .venv/bin/python -m unittest discover -s tests -t .
.venv/bin/ruff format --check . && .venv/bin/ruff check .    # CI (ruff 0.15.0)
.venv/bin/raiden-sim tasks                      # list scenes
.venv/bin/raiden-sim check --task hang_mugs     # build a scene, render every camera, report timing
```

Environment variables: `RAIDEN_SIM_ASSETS` (a local asset bundle instead of the
pinned Hub download), `RAIDEN_SIM_HUB_TESTS=1` (tests fetch the pinned bundle),
`RAIDEN_SIM_BLENDER_PYTHON` (Blender renderer).

## Layout

| Path | What it is |
|---|---|
| `raiden_sim/backend.py` | Entry point Raiden loads for `--sim` (`raiden.hardware` entry point) |
| `arm.py`, `camera.py` | Simulated follower arms (i2rt `Robot` methods) and cameras with their `.simcam` format |
| `taskspec.py`, `tasks/*.yaml` | Task specs: scene, objects, initial conditions |
| `world/` | One bimanual MuJoCo world from a task spec and the asset bundle: station, objects, deformables (flex, grains, spills), placement and layout, versioned materials |
| `materials/` | Versioned physical parameters; `LOCK.json` pins the released versions |
| `physics.py` | Realtime physics thread |
| `render/` | Renderers over consistent snapshots: MuJoCo (OpenGL), Filament, Blender Cycles (`blender/`), Gaussian-splat rooms; offline `rerender` |
| `live/` | `raiden-sim station`: the live station, its viewer panel and teleop pad |
| `policy/` | `raiden-sim policy`: run the released Raiden models on a simulated station |
| `assets.py` | Pinned asset bundle: Hub repo, tag and manifest SHA-256 |
| `cli.py` | The `raiden-sim` command |
| `tools/` | Maintainer tools: lock materials, upload asset bundles |
| `tests/` | unittest suite; `tests/test_station.py` records and converts a full episode through Raiden |

## Invariants: do not break these

- **Hardware only.** Never add control, IK, recording or conversion logic here;
  that belongs in Raiden. raiden-sim implements Raiden's `HardwareBackend`.
- **Sim output = real output.** Recordings use Raiden's own formats, so
  downstream code never branches on sim vs. real.
- **MuJoCo is pinned exactly** (`mujoco==4.0.0`, with a `[tool.uv]` override).
  Recordings store the version and replay refuses another.
- **Assets are pinned by hash.** `assets.py` holds the bundle tag and its
  manifest SHA-256. New bundles go through `tools/upload_assets.py`.
- **Locked materials are immutable.** Never edit a file listed in
  `materials/LOCK.json`; add a new version.
- **Docs:** edit `docs/guide/` here. Raiden copies it at a pinned commit with
  its `scripts/sync_sim_docs.py`.
- **Nothing internal.** This repository is public: no cloud account IDs, bucket
  names, hostnames, emails, people's names or home-directory paths in code,
  tests, tools or docs.

## Safety

`rd ... --sim` moves only simulated arms, but `--control leader` reads **real**
leader arms over CAN if they are connected. Don't run commands that touch CAN
devices unless a person at the station says so.

## Style

ruff format and ruff check (line length 88). Docstrings state units and frames.
