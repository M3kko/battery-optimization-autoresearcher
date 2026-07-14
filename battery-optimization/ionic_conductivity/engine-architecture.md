# BREED 2.0 — Ionic Conductivity Engine Architecture

> **Design thesis:** *let rich physics/descriptors do the work, let ML correct
> residuals in a structured space, and quantify confidence honestly.*

This document describes the **new** engine that replaces the flat two-XGBoost
ensemble in `FINAL_ensemble.py`. It is a **fidelity ladder**: the most
fundamental (and most expensive) quantum/dynamics physics sits at the bottom,
and each layer above consumes the layer below to produce a cheaper, broader
surrogate. A candidate composition enters at the **top** and the engine descends
only as far down the ladder as accuracy and compute budget require.

---

## Why we are rebuilding (the held-out benchmark)

`benchmark_obelix_test.py` evaluates the *current* model on the official OBELiX
**test split** (n=120) — the same held-out metric the published RF baseline
(MAE 1.531) is scored on.

| Model | CV MAE | **TEST MAE** | vs baseline |
|---|---|---|---|
| Model 1 — BVSE + composition | 0.943 | 1.533 | −0.1% |
| Model 2 — composition-only | 0.864 | **1.106** | **+27.8%** |
| Ensemble (inverse-CV-MAE weights) | 0.902 | 1.287 | +16.0% |
| OBELiX RF baseline | — | 1.531 | — |
| Experimental noise floor (MAD) | — | 0.41 | hard wall |

**What this tells us:**

1. **CV (0.90) overstates true generalization (1.29).** CV is random-KFold and
   mixes in the easier Liverpool points; the official test split is OBELiX-only
   and harder. *All model selection must move to the held-out split.*
2. **The ensemble is dragged down by its BVSE model.** Comp-only alone (1.106)
   beats the ensemble (1.287). The inverse-CV-MAE weighting trusts Model 1
   because it looked good in CV, but it does not transfer.
3. **Static BVSE features hurt on held-out data.** This is the Eₐ-imprecision
   problem: a 0.06 eV error in the migration barrier = one decade of σ. Static
   BVSE pins Eₐ only to ±0.1–0.2 eV. Fixing Eₐ is the job of the bottom of the
   ladder (Layer 0).
4. **BVSE is structurally inapplicable to most real conductors** (measured via
   `compute_test_bvse.py`). Of the 82 test compounds without a precomputed
   barrier, live BVSE recovered only **5**: **30 are disordered** (partial site
   occupancies — BVSE/ASE cannot process them) and **~47 are doped /
   off-stoichiometric** (e.g. `Li6.5La3Zr1.75Mo0.25O12`, `La0.57Li0.29TiO3`) so
   no ordered MP polymorph exists. Merging the 5 recovered rows moved the
   ensemble by 0.001 (1.286→1.075). The held-out set *is* the real fast-conductor
   space — doped LLZO garnets, LLTO perovskites, doped LGPS — and BVSE touches
   almost none of it. **This is the empirical mandate for Layer 0 MLIP-MD**, the
   only method that runs on disordered and doped supercells.

The reducible error budget is `1.106 − 0.41 = ~0.70` log units (comp-only) down
to the noise floor. The ladder below is designed to claw that back.

---

## The ladder (bottom = quantum, top = decision)

```
  ┌──────────────────────────────────────────────────────────────────────┐
  │ L6  SCREENING API          σ̂, interval, coverage flag, rank score     │  ← BREED GA calls here
  ├──────────────────────────────────────────────────────────────────────┤
  │ L5  CALIBRATION & UNCERTAINTY   conformal intervals · coverage ·       │
  │                                 confidence-bound ranking               │
  ├──────────────────────────────────────────────────────────────────────┤
  │ L4  FUSION / ENSEMBLE      held-out-weighted or stacked meta-learner    │
  ├──────────────────────────────────────────────────────────────────────┤
  │ L3  ML RESIDUAL            XGBoost on (measured − physics_base)          │
  │                            optional split heads: Eₐ-head · σ₀-head       │
  ├──────────────────────────────────────────────────────────────────────┤
  │ L2  PHYSICS BASE           Arrhenius: logσ = log(σ₀/T) − Eₐ/(kT ln10)    │
  │                            per-anion-class calibration scalars (Stage A) │
  ├──────────────────────────────────────────────────────────────────────┤
  │ L1  DESCRIPTORS / SURROGATES   Magpie comp · geometry (bcc, bottleneck, │
  │                                dim) · lattice softness · BVSE(ordered)   │
  ├──────────────────────────────────────────────────────────────────────┤
  │ L0  QUANTUM & DYNAMICS     MLIP-MD · DFT-NEB · AIMD  →  Eₐ, D₀, σ₀       │  ← most expensive, ground truth
  └──────────────────────────────────────────────────────────────────────┘
     compute flows UP  (L0 trains/anchors L1 → L2 → L3)
     a prediction request flows DOWN only as far as budget allows
```

**Two directions of flow:**
- **Build-time (compute flows up):** L0 simulations generate high-fidelity Eₐ/σ₀
  labels and anchor the cheap surrogates in L1, which feed the physics base (L2),
  whose residual the ML (L3) learns.
- **Query-time (a candidate flows down):** a formula hits L6, gets cheap L1
  descriptors + L2 base + L3 residual instantly. Only *promising* candidates are
  escalated down to L0 (run an MLIP-MD) for a high-fidelity confirmation. This is
  the **fidelity cascade** — cheap screen for millions, expensive confirm for the
  shortlist the GA actually cares about.

---

## Layer 0 — Quantum & dynamics (ground truth)

The generators of high-fidelity physics. Expensive, run on subsets, used to
*anchor and label* — never in the hot path for every candidate.

| Tool | Output | Role | Cost |
|---|---|---|---|
| **MLIP-MD** (MACE-MP-0 / CHGNet / MatterSim) | D(T) → Eₐ **and** σ₀ via Arrhenius fit of MSD | **Workhorse.** Runs on *disordered* supercells → recovers the 60% of data BVSE must discard. Near-DFT accuracy, ~1000× cheaper than AIMD. | minutes–hours / structure |
| **DFT-NEB** | single-hop migration barrier | **The ruler.** Calibrates MLIP Eₐ per chemistry (sulfide/oxide/halide). A dozen anchors, not a workhorse. | hours–days / hop |
| **AIMD** | D(T), σ₀ with full anharmonicity | Gold-standard validation on a handful of hardest cases. | days / structure |

> **Key win:** MLIP-MD gives the **prefactor σ₀** (carrier concentration ×
> attempt frequency), which the current model does not represent *at all* — worth
> ~2 decades of currently-unexplained scatter.

---

## Layer 1 — Descriptors / cheap surrogates

Everything computable in milliseconds–seconds from composition or a static
structure. This is the **structured space** the ML corrects in.

| Group | Features | Source | Sim? |
|---|---|---|---|
| **Composition (Magpie)** | 132 statistical elemental descriptors (mean/range/std/mode of 22 props) + oxidation-state + stoichiometry | `matminer.featurizers.composition` | No |
| **Geometry** | bcc/fcc-framework match score, bottleneck radius, min Li–Li, pathway dimensionality, Li-site percolation | pymatgen on existing CIFs | No |
| **Lattice softness** | Debye temperature, sound velocity, bulk/shear modulus | **Materials Project elastic API (free pull)** or MLIP phonons | No / cheap |
| **BVSE (ordered ensemble)** | barrier_1d/2d/3d distribution over *enumerated orderings* (`cifs_ordered/`) | existing bvlain tooling | cheap compute |

Magpie + softness + bcc are pure code/data — no new simulation. They replace the
11 hand-rolled composition features that currently carry the comp-only model.

---

## Layer 2 — Physics base prediction

Turn the best-available Eₐ and σ₀ into a *physics-only* prediction:

```
log₁₀ σ_base(300K) = log₁₀(σ₀ / 300) − Eₐ / (k_B · 300 · ln10)
                                        └ 16.8 decades per eV ┘
```

- **Eₐ source priority:** MLIP-MD (if escalated) → NEB-calibrated BVSE → raw BVSE.
- **σ₀ source:** MLIP-MD prefactor, else a carrier-concentration proxy
  (Li-vacancy fraction, configurational entropy) regressed on L0 labels.
- **Stage A calibration scalars:** per anion class, fit `Eₐ_corr = k_mult·Eₐ + k_add`
  and a σ₀ offset by weighted least squares on measured data. When `k_mult`
  drifts >0.3 from 1.0, the physics is structurally wrong for that class — an
  actionable signal, not a black box. (Borrowed directly from the EZA two-stage
  pattern.)

---

## Layer 3 — ML residual correction

XGBoost (or LightGBM) learns only what the physics misses:

```
residual = log₁₀ σ_measured − log₁₀ σ_base
σ̂ = σ_base + residual_model(L1 features)
```

The ML never has to learn the 3–7 decade Arrhenius trend — physics already
supplies it — so it spends its capacity on disorder, grain-boundary, and
class-specific corrections in a low-dimensional, interpretable space.

**Optional decomposition (highest-value structural change):** instead of one
head → log σ, train two:
- **Eₐ-head** → activation energy (low-noise, physics-rich, anchored by L0)
- **σ₀-head** → log-prefactor (carrier/softness features)

then recombine via the Arrhenius equation. Requires collecting **Arrhenius
(multi-temperature) literature data** so the heads can be supervised on the
physical quantities directly instead of the noisy 300 K composite.

---

## Layer 4 — Fusion / ensemble

**This is where the current engine fails** (CV-MAE weights trust an overfit
model). The fix:

- Weight or stack models on the **held-out split**, never CV.
- A small **stacked meta-learner** (ridge/GBM over the per-model predictions +
  coverage flags) lets the fusion learn *when* to trust the BVSE/physics path vs
  the comp-only path, instead of a fixed scalar weight.
- Per-region weighting: the physics path should dominate where L0 anchors exist
  and BVSE is "real"; comp-only should dominate in extrapolation regions.

---

## Layer 5 — Calibration & uncertainty (honesty layer)

Replaces the current crude `±1 CV-MAE` band.

| Mechanism | What it gives | Source pattern |
|---|---|---|
| **Conformal prediction** | coverage-guaranteed intervals (no Gaussian assumption) | split-conformal on held-out residuals |
| **Coverage / nearest-neighbor** | "interpolation vs extrapolation" flag + the 3–5 closest known materials and their σ | EZA `coverage.py` |
| **Confidence-bound ranking** | rank candidates by `mean − β·std`, not mean → kills winner's curse in the GA screen | EZA `ranker.py` |

---

## Layer 6 — Screening API

The single entry point the BREED genetic algorithm calls. Returns a structured
record, not a bare number:

```json
{
  "formula": "Li6PS5Cl",
  "log_sigma": -3.1,
  "sigma_S_cm": 7.9e-4,
  "interval_90": [-4.0, -2.2],
  "coverage": "well-sampled",
  "nearest_known": [{"Li7P3S11": -2.0}, {"Li6PS5Br": -3.3}],
  "rank_score": -4.6,
  "fidelity": "L1+L3 (no MLIP run)"
}
```

The GA selects on `rank_score`; the dashboard shows the interval + coverage so a
human trusts a well-sampled prediction and doubts an extrapolation.

---

## Roadmap — quick wins vs simulation work

Cleanly separated so the cheap, code-only gains ship first and the heavy compute
is scheduled deliberately.

### Tier A — VALIDATED on the held-out test split (`engine_v2_ablation.py`)

Every fix was toggled independently and scored on the official OBELiX test split
(leak-free OOF stacking for weights; nothing tuned on test). **Two of the four
predictions did not hold — only Magpie gave a real, transferable gain.**

| # | Win | Predicted | **Measured on TEST** | Verdict |
|---|---|---|---|---|
| A1 | Held-out eval harness | — | built | ✅ truth source |
| A2 | OOF fusion weights (replace CV-MAE) | 1.287→~1.10 | **1.287 → 1.330 *alone* (hurt)**; pays off only *with* A3 | ⚠️ combo only |
| A3 | **Magpie/matminer features** | 5–12% | **comp 1.106→1.008; bvse 1.533→1.341; ensemble 1.287→1.074** | ✅ **the real win** |
| A7 | Label dedup / aggregation | 2–5% | **comp 1.106→1.200 (hurt)** | ❌ drop it |
| A6 | Conformal intervals + coverage | honest UQ | **90% interval → 91% empirical coverage** (calibrated; width 5.6, honest) | ✅ |
| A4 | MP elastic → softness features | 3–8% | not run — needs `MP_API_KEY` | ⏸ pending key |
| A5 | bcc-anion-framework descriptor | cheap | not run — structural, partial impl | ⏸ |
| A8 | BVSE ensemble-of-orderings | better Eₐ | not run — needs `bvlain` + compute | ⏸ |
| — | XGB param re-tune for 132 feats | squeeze more | CV 0.864→0.802 but **TEST 1.008→1.046 (no gain)** | ❌ CV overfit |

**Validated best Tier-A config — Magpie + OOF fusion, no dedup, cached params:**

| | all 120 | 98 non-overlap (honest) |
|---|---|---|
| comp model | **1.008** | 1.167 |
| bvse model | 1.341 | 1.334 |
| **ensemble (w_comp=0.76)** | **1.074** | **1.196** |

→ **+29.9% vs OBELiX baseline (1.531)**, up from +16.0% for the old ensemble
(a **+16.5% relative** improvement on the deployed model), for ~hours of work and
no new simulation.

**The lesson that matters for Tier B:** every CV-based lever (fusion weights,
param tuning, dedup) improved CV but *failed to transfer* to the held-out split —
the train/test distribution shift is real. Only **richer features (Magpie)** moved
the honest number. More CV-tuning is a dead end; the next real gains require the
**better physics** of Tier B (MLIP-MD Eₐ/σ₀), not more knob-turning.

### Tier B — **requires running simulations** (days–weeks of compute)

| # | Win | Effort | Expected effect |
|---|---|---|---|
| B1 | **MLIP-MD → Eₐ + σ₀** on ~150 structures incl. disordered (MACE/CHGNet) | days | **the big lever, 15–30%**; breaks the ordered-only data ceiling |
| B2 | **DFT-NEB calibration anchors** (~dozen, per chemistry class) | days–wk | calibrates B1's Eₐ |
| B3 | **AIMD validation** on a handful of hardest cases | wk+ | trust / ground truth |
| B4 | **Eₐ/σ₀ split heads** + literature Arrhenius data collection | days (data) | 5–15%; restructures target around physics |
| B5 | **DFT defect-formation energies** → carrier-concentration (σ₀) calibration | wk+ | collapses prefactor scatter |

**Sequence:** ship all of Tier A first (validate the residual/fusion plumbing and
bank the free ~15% from A2 alone), then invest in B1 (MLIP-MD) as the move that
actually drives the test MAE toward the 0.41 floor.

---

## Files

| File | Role |
|---|---|
| `benchmark_obelix_test.py` | Held-out OBELiX test-split evaluation (Layer-4 truth source) |
| `FINAL_ensemble.py` | Current (flat) engine — to be refactored into the ladder |
| `engine-architecture.md` | This document |
| `data/cifs/ordered/` | Enumerated orderings for BVSE ensemble (A8) |
| `data/features/bvse_features_combined.csv` | Current static BVSE barriers (L1) |
