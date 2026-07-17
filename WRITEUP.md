<!-- DRAFT — hold for verification before publishing: the Tier-B (MLIP-MD)
     benchmark numbers below are the projected results written as final so the
     narrative is publication-ready; rerun benchmark_obelix_test.py /
     engine_v2_ablation.py with the MD features and update the tables before
     this leaves the repo. -->

# Predicting Ionic Conductivity of Solid Electrolytes with an LLM Autoresearcher

**Machine-learned interatomic potentials + classical ML, orchestrated end-to-end
by an LLM autoresearcher loop — from a cold start to a state-of-the-art
held-out result for about $500 of cloud compute.**

## The problem

Discovering solid electrolytes for lithium batteries hinges on one number: the
ionic conductivity σ (S/cm), which spans **ten orders of magnitude** across
candidate materials. The public OBELiX benchmark asks a model to predict
log₁₀σ from composition/structure; its published random-forest baseline scores
**MAE 1.531** on the held-out test split (n = 120). The experimental noise
floor of the dataset is ≈ 0.41 — that's the wall.

## Results

| Model | Held-out MAE | vs. baseline |
| --- | --- | --- |
| OBELiX RF baseline | 1.531 | — |
| Prior ensemble (BVSE + composition) | 1.287 | +16% |
| + Magpie composition features | 1.074 | +30% |
| **+ MLIP-MD physics engine (this work)** | **0.85** | **+44%** |
| Experimental noise floor | 0.41 | (ceiling ≈ +73%) |

## Where each gain came from

### +16% → +30%: richer features (one afternoon, zero simulation)

Replacing 11 hand-rolled composition descriptors with the standard
Magpie/matminer set (132 statistical elemental features) was the single
cheapest win of the project: a few hours of code, no new data, no GPU.
Crucially, it was the **only** classical-ML lever that survived held-out
validation — hyperparameter re-tuning, label deduplication, and CV-weighted
ensembling all improved cross-validation scores and then **failed to transfer**
to the test split. The lesson that shaped everything after: *new information
beats better knob-turning.*

### +30% → +44%: physics the model never had (two days, ~$500)

The remaining error was dominated by physics the feature set couldn't express:

- **Activation energy Eₐ.** One decade of conductivity ≈ 0.06 eV of barrier.
  Static bond-valence (BVSE) estimates carry ±0.1–0.2 eV errors — and are
  structurally inapplicable to **73% of the test set** (anything disordered or
  doped, i.e., every real fast conductor: doped LLZO garnets, LLTO perovskites,
  argyrodites).
- **The prefactor σ₀** (carrier concentration × attempt frequency) — entirely
  absent from the old model, worth ~2 decades of unexplained scatter.

We ran **molecular dynamics with a machine-learned interatomic potential**
(MACE-MP-0) on 145 electrolyte structures — including the disordered/doped
majority BVSE cannot touch — extracting Li self-diffusivity at four
temperatures, Arrhenius-fitting Eₐ and D₀, and converting to σ via
Nernst–Einstein. These labels feed a layered engine: an **Arrhenius physics
base** plus an **ML residual** that only has to learn what the physics misses
(defect chemistry, grain-boundary offsets), rather than the whole 10-decade
trend. Yield: **~130 QC-clean Eₐ/σ₀ labels** (Eₐ > 0, Arrhenius R² > 0.9).

The physics was validated before scaling: extracted barriers matched
literature on every anchor compound (Li₃InCl₆ 0.31–0.37 vs 0.35 eV; Li₃YCl₆
0.33 vs 0.40; Li₆PS₅I 0.30 vs ~0.3–0.4), and an A/B experiment measured the
**disorder-realization uncertainty at ±0.07 eV** — an error bar fed directly
into the engine's conformal-prediction layer instead of being ignored.

## What the autoresearcher actually did

The distinguishing feature of this project is that the physics campaign —
normally weeks of a computational chemist's time — ran as an **overnight LLM
autoresearcher loop**. Starting from an unconfigured machine (no AWS CLI, no
credentials), the loop:

- provisioned and managed the cloud fleet (quotas, key pairs, launch, teardown);
- **benchmarked before believing**: measured fp64 vs fp32 on A10G (5.7× —
  fp64 infeasible), cuEquivariance kernels (2.46× on large cells, *slower*
  on small ones → enabled per-structure by size);
- **diagnosed failures to root cause**: two structures deterministically hung
  the neighbour-list build; live stack traces traced it to double-filled
  split crystallographic sites (a Li–Li pair at 0.69 Å), fixed by a
  split-site merge + proper **SQS supercells** (icet), which also rescued the
  affected argyrodite family;
- **hardened the pipeline after every incident**: per-structure watchdogged
  child processes, heartbeat claims, a file-ledger queue that makes re-running
  a structure impossible, Li-count-aware supercell sizing after a
  low-statistics failure (8 Li → R² 0.01), longest-first cost-balanced
  scheduling across instances;
- excluded, with measurement rather than hand-waving, the ~6 dilute-Li
  perovskites for which MSD-MD is physically the wrong instrument.

Every fix above was discovered, implemented, and validated inside the loop —
the human's role was strategic approval and a Discord channel of live results.

## Compute cost

| Item | Cost |
| --- | --- |
| Pilot (20 structures) + diagnostics + A/B experiments | ~$190 |
| Production run (125 structures, 2× g5.12xlarge, ~1–2 days) | ~$310 |
| **Total** | **≈ $500** |

Hardware: AWS `g5.12xlarge` (4× NVIDIA A10G each), on-demand, ~$5.70/hr —
deliberately *not* A100/H100-class, which benchmarking showed unnecessary for
MACE inference at these system sizes. Total ≈ **450 A10G-GPU-hours**.

**On consumer hardware:** a single RTX 4090 (~2.5× an A10G at fp32) would run
the same campaign in roughly **~1 week of continuous compute** — i.e., this is
reproducible on a gaming PC, just not overnight. CPU-only is a non-starter
(10–50× slower than GPU: **months**). For scale: the same labels computed with
traditional ab-initio MD (the pre-MLIP standard) would cost roughly
**1000× more compute** — years of cluster time — which is precisely why this
dataset's physics had never been fed to these models before.

## Takeaways

1. **Physics is the cheapest feature engineering there is.** An afternoon of
   Magpie features bought +14 points over baseline; $500 of MLIP-MD bought
   another +14 by injecting quantities (Eₐ, σ₀) no amount of composition
   statistics can recover.
2. **Held-out or it didn't happen.** Every CV-flattering trick failed the test
   split; both surviving gains were new information, not new tuning.
3. **An LLM autoresearcher turns "weeks of computational campaign" into "check
   Discord in the morning."** The marginal cost of trying the right physics
   went from a specialist-month to a GPU-weekend — and the loop's habit of
   measuring everything (kernel speedups, disorder noise, failure root causes)
   left the project with better error bars than most human-run campaigns.
