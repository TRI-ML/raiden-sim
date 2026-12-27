# raiden-sim

A simulated YAM station for [Raiden](https://github.com/TRI-ML/raiden). Install
it next to Raiden and add `--sim` to an `rd` command: the station's own
controller, teleoperation, IK, recorder, policy server and converter run
unchanged against simulated arms and cameras. raiden-sim supplies only the
hardware, through Raiden's hardware-backend interface.

**[Documentation](https://tri-ml.github.io/raiden/sim/)**, the Simulation section
of the Raiden docs, built from [`docs/guide/`](docs/guide/).

[Camera perturbation experiments](experiments/camera_perturbation/README.md):
reproduction commands, frozen IC/noise assignments, plotting scripts, CSVs and figures.

**Key features**

- **Nine benchmark tasks**: digital twins of the real stations' tasks, with
  initial-condition banks fitted to the demonstrations.
- **Same commands**: `rd teleop`, `record`, `replay`, `serve`, `calibrate`,
  `convert` and the rest run unchanged with `--sim`, with real leader arms,
  SpaceMice or the mouse.
- **A live sim station**: one running station with a browser panel for tasks,
  initial conditions and commands; `rd --sim` commands attach to it.
- **Released policies**: the Raiden models drive the sim station as they were
  evaluated.
- **Deformables**: bread, tea bag, towel, bristles, beans and spills on MuJoCo
  4.0 flex, with versioned, hash-locked materials.
- **Three renderers**: MuJoCo (OpenGL) in real time, Filament, and Blender Cycles with
  Gaussian-splat rooms of the real labs.
- **Pinned and recorded**: exact MuJoCo version, assets pinned by manifest hash,
  and a full provenance record in every episode.

## Install

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e ".[viewer]"
raiden-sim fetch           # the pinned asset bundle
raiden-sim blender-setup   # optional: Blender for photorealistic camera images
```

## Use

```bash
rd teleop --sim --sim-task hang_mugs --control spacemouse \
  --spacemouse-path-l <left> --spacemouse-path-r <right>
rd record --sim --sim-task hang_mugs --control leader
rd serve  --sim --sim-task hang_mugs --action-type joint
raiden-sim station --task toast_bread   # one live station; rd --sim commands attach to it
raiden-sim policy --task ToastBread --model pi05 --server <host>:8000
```

`raiden-sim tasks` lists the scenes. See the documentation for options, the sim
station, policies, rendering and reproducibility.

## Development

```bash
RAIDEN_SIM_ASSETS=<local bundle> .venv/bin/python -m unittest discover -s tests -t .
```

Without `RAIDEN_SIM_ASSETS`, tests that need assets are skipped (set
`RAIDEN_SIM_HUB_TESTS=1` to use the pinned Hub bundle). `tests/test_station.py`
records and converts a full episode through Raiden's unchanged station code.
New asset versions are published with `tools/upload_assets.py <dir>`, which
tags `vX.Y.Z` and prints the hash to pin; new material versions are locked with
`tools/lock_materials.py`.

The user docs are `docs/guide/`; edit them here, not in the Raiden repo, which
copies them at a pinned commit.

## Disclaimer

raiden-sim is research software provided **as-is**, without warranty of any
kind. See [Raiden's disclaimer](https://github.com/TRI-ML/raiden#disclaimer).
