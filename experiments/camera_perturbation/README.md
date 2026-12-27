# Camera perturbation experiments

This directory contains the frozen numerical results, figures, plotting code,
and IC/noise assignments for the camera-extrinsics experiment, plus a parallel
launcher for new rollouts on the current simulator.

The historical report has **1,960 completed episodes: seven policy variants ×
four tasks × 35 IID ICs × two camera conditions**. Every policy has **140 nominal
and 140 perturbed episodes**. Both conditions are simulation.

![Success, progress and performance retained](artifacts/overview.png)

## Report artifacts and plotting data

| Artifact | Files |
| --- | --- |
| Main three-panel figure | [PNG](artifacts/overview.png), [PDF](artifacts/overview.pdf) |
| Supplementary per-task success | [PNG](artifacts/task_success.png), [PDF](artifacts/task_success.pdf) |
| Supplementary per-task progress | [PNG](artifacts/task_progress.png), [PDF](artifacts/task_progress.pdf) |
| Supplementary per-task retention | [PNG](artifacts/task_retention.png), [PDF](artifacts/task_retention.pdf) |
| All selected episode scores | [episodes.csv](plotting/episodes.csv), 1,960 rows |
| Overall and per-task summaries | [overall.csv](plotting/overall.csv), [per_task.csv](plotting/per_task.csv) |
| Paired changes and retention, with SEs | [camera_effects.csv](plotting/camera_effects.csv) |
| Nominal comparison with the reference inventory | [reference_parity.csv](plotting/reference_parity.csv) |
| Separate radius summaries | [by_radius/](plotting/by_radius/) |
| Selected ICs and exact camera draws | [cohort.json](cohort.json), [noise_manifest.json](noise_manifest.json) |
| Plotting code, palette and licensed fonts | [plot.py](plotting/plot.py), [combined_figure.py](plotting/combined_figure.py), [theme](plotting/raiden_theme.json), [fonts](plotting/raiden_fonts/) |
| Artifact/data checksums | [SHA256SUMS](SHA256SUMS) |

These artifacts reproduce the historical report's numbers. Infrastructure
addresses, account information, operator identities, raw videos and model-service
credentials are not part of this package. The selected episode CSV retains a
source-category identifier so mixed runtime provenance remains visible.

## Replot offline

Use a separate plotting environment; the versions below reproduce the archived
figures independently of the simulator installation. From the repository root:

```bash
uv venv --python 3.11 .plotvenv
uv pip install --python .plotvenv/bin/python \
  -r experiments/camera_perturbation/plotting/requirements.txt
.plotvenv/bin/python experiments/camera_perturbation/plotting/plot.py \
  --all-radii --output experiments/camera_perturbation/figures
```

This generates the main three-panel figure and three supplementary figures, as
PNG, PDF and SVG, for all radii together and each 10/20/30 cm subset. Without
`--all-radii`, it generates just the four all-radii figures. `--radius-mm 200`
selects only the 20 cm subset. Dependencies need installation once; plotting
afterward is offline. Figures use blue for nominal and red for perturbed, with
solid policy-colored retention bars and the supplied fonts.

## Cohort and endpoint definitions

- Six variants share identical reference ICs. **ASPIRE high retains its historical
  35 ICs per task**, whose IDs and runtime differ. The five-policy reference
  comparison excludes ASPIRE high and the separately trained Flex-π RGB variant.
- Cleanup Spill uses the following **1-based** IDs:
  `2,4,5,6,9,10,11,12,13,16,17,18,19,22,23,24,26,28,29,30,31,33,34,35,37,38,39,40,43,44,45,46,47,49,50`.
  Simulation seeds and the current policy CLI's IC indices are zero based. The
  other task-specific sets are in `cohort.json`. Do not replace them with `0-34`.
- Every task/IC receives **one assigned radius**: 100, 200 or 300 mm. The six
  reference-matched variants have 49/46/45 ICs across these subsets; ASPIRE high
  has 48/48/44. Each sums to 140. These are subset counts, not missing runs.
- Success means **final rubric progress exactly 1.0**, for both the report and
  reference inventory. The native success flag is an audit field. Episode
  progress is stored as a fraction; summary `_pct` columns are percentages and
  differences/SEs ending in `_pp` are percentage points.
- Overall means weight the four tasks equally. Retention is
  `100 × paired perturbed mean / nominal mean`, not the mean of per-episode ratios.
  Error bars are **one covariance-aware paired delta-method standard error**,
  not 95% confidence intervals. Zero nominal means yield undefined retention;
  success retention uncertainty is omitted if either arm has no full completions.
- `reference_parity.csv` differences are report minus reference on the same ICs.
  Similar means are not a formal equivalence test. The reference snapshot had
  3,490 episodes; the comparisons use only the selected shared ICs.
- Historical and image-runtime pairs coexist in the report. Existing complete
  pairs were retained; replacements and missing reference IDs use completed image
  pairs. No selection uses outcomes. ASPIRE high and low also had different
  clocks/timeouts, so their contrast is not an effort-only causal experiment.

Flex-π RGB is the separately trained RGB checkpoint **095340**, rather than the
RGBD checkpoint with depth omitted. Its archived checkpoint SHA-256 is
`36a8dd212037786e5bbfc3a16a2ca2ee7ade90290914c74c515cf1b4451f6ffa`.
Flex-π RGBD is a separate variant; Cosmos3 is RGB-only. Serve each checkpoint
using its own released model implementation. The launcher checks the Flex-π
server's depth requirement; checkpoint identity must also be checked when serving.

## Run the same camera treatment on current main

Install the simulator and prepare the model servers as in the
[policy guide](../../docs/guide/policies.md). The historical runs used an earlier
simulator/assets and separate agent runtime. **New rollouts on this branch use
current main and its pinned assets; they are a new experiment.** The historical
figures and CSVs remain unchanged. Bit-for-bit historical rollout reproduction
requires the original runtime and services in addition to these camera settings.

The physical ego-camera translation is expressed in the left-arm base frame.
Rotation is about a sampled camera-frame axis, with signed angle drawn from a
Gaussian of standard deviation 7.5 degrees. A stable task/seed draw determines
direction, axis and angle. Changing the radius preserves those draws. Reported
calibration remains nominal; stereo views follow the moved physical camera.
Wrist poses and physics geometry stay unchanged. Nearby camera-mount exclusions
apply only to ego rendering and are reset between ICs.

For one isolated rollout:

```bash
raiden-sim policy --task SortUtensils --model cosmos3 --server localhost:8000 \
  --ic 2 --ego-bump 200,7.5 --ego-bump-distribution fixed-radius \
  --out new_runs/noisy
```

The exact radius for a selected IC comes from `noise_manifest.json`; the above
is a command syntax example. A nominal control omits the two `--ego-bump` flags.
The default `gauss` distribution interprets MM as per-axis standard deviation;
the saved experiment uses **`fixed-radius`**. The result JSON includes the
random seed, translation, angle, and nominal/rendered/reported transforms under
`camera_perturbation`. Noise is supported with `--task`, not the live-station mode.

Validate the full saved design and export a plan without running anything:

```bash
python experiments/camera_perturbation/run.py --verify
python experiments/camera_perturbation/run.py --method cosmos3 > cosmos_jobs.jsonl
```

To execute all 280 episodes for one policy, on an assigned GPU:

```bash
CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl \
python experiments/camera_perturbation/run.py --method cosmos3 \
  --server localhost:8000 --execute --workers 4 --output new_runs
```

`--task SortUtensils` restricts a rerun to its 70 nominal/noisy episodes.
`--condition iid` or `--condition ood_camera` selects one arm. `--shard-count 4
--shard-index 0` selects the first of four disjoint shards; give the other workers
indices 1–3. Use `--workers` to set local concurrency to available resources.
Each episode has a unique output directory; existing directories are rejected
instead of overwritten. A failed process or missing result is recorded as an
error and makes the launcher return nonzero. It never substitutes a historical
score for a failed new rollout.

`--seconds 2 --renderer mujoco` is useful for a smoke test in a separate output
directory; smoke runs are not full evaluation episodes. For experiments retain
the Blender renderer, full task duration, correct checkpoint and inference
settings, and all outcomes. The current policy runner records videos and traces;
rubric scoring of new traces is an additional evaluation dependency, not supplied
by the plotting script.

The launcher executes the five learned-policy variants (`pi05`, `foundry`,
`flexpi`, `flexpi_rgb`, `cosmos3`). It can export exact IC/noise plans for
`aspire62_low` and `aspire62_high`; executing those requires their external agent
runtime. The saved ASPIRE settings were:

| Setting | Low | High |
| --- | --- | --- |
| Station limit | 360 s | effectively disabled |
| Tool timeout | 900 s | 240 s |
| Evaluation clock | reference station protocol | 1,800 s wall minus render time |
| Client/bench outer wall limits | 7,800 / 7,140 s | 86,400 / 86,400 s |
| Simulation limit | 1,200 s | 1,200 s |
| IC selection | reference 35/task | historical 35/task |

Preserve these distinctions when interpreting the archived results. Re-running
both efforts on one shared clock/cohort is a separate controlled comparison.

## Implementation checks

```bash
MUJOCO_GL=egl python -m unittest tests.test_camera_noise \
  tests.test_camera_perturbation tests.test_camera_experiment
```

Tests cover saved random draws, exact radii, actual physical camera transforms,
unchanged reported calibration/wrist views/physics, visibility reset between ICs,
renderer cache refresh, CLI validation, complete pairing and disjoint sharding.
The source changes are in `raiden_sim/policy/camera_noise.py`, `episode.py` and
the policy CLI. No controller or inverse-kinematics changes are needed.
