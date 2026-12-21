# Contributing to raiden-sim

raiden-sim supplies simulated hardware to [Raiden](https://github.com/TRI-ML/raiden).
Changes to control, IK, recording or conversion belong in Raiden, not here.
Coding agents: also read `AGENTS.md`.

## Set up

```bash
git clone https://github.com/TRI-ML/raiden-sim.git && cd raiden-sim
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e ".[viewer,dev]"
.venv/bin/raiden-sim fetch               # the pinned asset bundle
uv tool run pre-commit install           # optional: ruff on every commit
```

## Before you open a pull request

```bash
.venv/bin/python -m unittest discover -s tests -t .
.venv/bin/ruff format . && .venv/bin/ruff check .
python tools/lock_materials.py --check        # CI: released materials are unchanged
```

Tests that need the asset bundle skip without it. Set `RAIDEN_SIM_ASSETS` to a
local bundle, or `RAIDEN_SIM_HUB_TESTS=1` to use the pinned one, to run them all.
`tests/test_station.py` records and converts a whole episode through Raiden, so
run it whenever you change the backend, arms or cameras.

## Guidelines

- **Small, focused PRs** with a test for each behaviour change.
- **Sim output must match real output.** Recordings use Raiden's formats.
  Don't add sim-only fields that downstream code would have to branch on.
- **MuJoCo stays pinned exactly.** A version change invalidates recorded
  episodes; discuss it in an issue first.
- **Materials:** never edit a version listed in `raiden_sim/materials/LOCK.json`;
  add a new version with `tools/lock_materials.py`.
- **Assets:** new bundles are published with `tools/upload_assets.py`, and
  `assets.py` pins the tag and the manifest hash.
- **Docs:** user docs are `docs/guide/`; Raiden copies them into its site.

## License

By contributing, you agree that your contribution is licensed under the
repository's [LICENSE](LICENSE).
