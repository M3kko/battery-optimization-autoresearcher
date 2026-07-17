1. MP elastic / lattice-softness features (A4) — predicted 3–8%, needs only a free Materials Project API key and an afternoon; it's sitting in the ablation harness un-run. Cheapest untested win on the board.
2. Eₐ/σ₀ split heads (B4) — 5–15%, requires collecting multi-temperature literature data (data work, no GPU). Pairs naturally with the MD results, since MD produces exactly those two quantities.

## Pilot follow-up (queued, in order — watchers + Claude tasks armed)

1. **Shard B drains (~7 h from 17:56 UTC start):** cuEquivariance A/B benchmark on
   instance 2 (script staged at `aws/cueq_ab_benchmark.py`, posts speedup to
   Discord) → pull results → **terminate i-01f567b1a250a9ccc**.
2. **Shard A drains (~12–13 h):** pull results → **terminate i-0a63d15a8a91e5277**
   → commit the `md_runs/*.json` ledger.
3. **Physics gate:** extracted Eₐ vs literature (LLZO ≈0.30, LGPS ≈0.25,
   Li3InCl6 ≈0.35, Li3YCl6 ≈0.40 eV; ±0.1 eV) + Arrhenius R² sanity. Only then
   spend on the full run.
4. **Full 130 run:** cost-balanced shards (not row order), g5 vs g6e decided by
   the measured cueq speedup, cueq-enabled bootstrap. Re-quote before launch.