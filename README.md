# Battery Optimization via Autoresearcher

Machine-learning pipeline for predicting the ionic conductivity (log₁₀σ) of
lithium solid electrolytes, plus an autoresearcher loop for expanding the model
with physics-based simulation. Source lives in
[`battery-optimization/ionic_conductivity/`](battery-optimization/ionic_conductivity/).

## Where things stand

**Validated on held-out OBELiX test set (n = 120):**

| Model | Held-out MAE | vs. OBELiX RF baseline (1.531) |
| --- | --- | --- |
| Prior ensemble | 1.287 | +16% |
| **Magpie-feature ensemble** | **1.074** | **+30%** |

The headline ~0.90 figure seen elsewhere was *cross-validation* MAE, which is
optimistic; the honest, comparable number is the held-out result above. Of the
approaches tried, only **Magpie / matminer composition features transferred** to
held-out data — OOF-fusion alone, deduplication, and XGBoost hyperparameter
re-tuning all improved CV but *not* test performance. Dataset noise floor ≈ 0.41
MAD.

## The plan: MLIP-MD as the next phase

**Motivation.** Bond-valence site-energy (BVSE) screening is blind to ~73% of
the materials of interest — anything disordered or doped. Measured directly
(`compute_test_bvse.py`): only 5 of 82 test compounds were BVSE-computable.

**Approach.** Use machine-learned interatomic potential molecular dynamics
(MLIP-MD, MACE-MP-0) on disordered / doped supercells to extract an activation
energy (Eₐ) and prefactor (σ₀) the model has never had access to. The engine
then combines a **physics base (Arrhenius) with an ML residual** — see
[`engine-architecture.md`](battery-optimization/ionic_conductivity/engine-architecture.md).

**Pipeline scripts:**

- `select_structures_for_md.py` → builds the MD worklist (`md_worklist.csv`, 150
  structures; `md_pilot20.csv`, a 20-structure pilot)
- `mlip_md_pilot.py` → runs MLIP-MD; Arrhenius / Nernst-Einstein conductivity
  computed downstream (smoke-tested on CPU — plumbing verified)
- `benchmark_obelix_test.py`, `engine_v2_ablation.py` → held-out benchmarking
  and ablations
- `compute_test_bvse.py` → BVSE coverage measurement
- `tune_comp_magpie.py` → composition + Magpie tuning

## Compute / GPU ramp plan

The full 150-structure worklist is roughly **2 GPU-days**, so cost is not the
constraint — GPU quota is.

- **Target hardware:** `g5.12xlarge` (48 vCPU, 4× NVIDIA A10G) in the
  `us-east-2` region. One instance runs the full worklist in ~2 days; two
  instances in ~1 day.
- **Quota to raise:** service-quota code `L-DB2E81BA` ("Running On-Demand G and
  VT instances", measured in vCPUs). Requesting 96 vCPUs = 2× `g5.12xlarge`;
  48 vCPUs (1 instance) is a sufficient fallback that still unblocks the run.
- **Stay on-demand for now.** Spot capacity is a separate quota (`L-3819A6DF`),
  but `mlip_md_pilot.py` has no checkpointing yet — add checkpointing before
  moving to spot. P-class instances (p4d / A100) are overkill for MACE
  inference and are skipped.

## Environment

Python venv with `xgboost`, `optuna`, `pymatgen`, `matminer`, `bvlain`,
`mp-api`, and `mace-torch` (plus Homebrew `libomp` on macOS). Downloading the
MACE model on macOS requires `SSL_CERT_FILE=$(python3 -m certifi)`. See
`requirements.txt` for pinned versions.
