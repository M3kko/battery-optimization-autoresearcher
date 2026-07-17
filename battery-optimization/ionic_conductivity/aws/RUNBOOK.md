# MLIP-MD on AWS — Runbook & Checklist

Hardware: **g5.12xlarge (4× NVIDIA A10G)** in **us-east-2**, on-demand,
~$5.70/hr. NOT A100s — P-class is overkill for MACE inference (see README).
No spot until the runner has been proven (it checkpoints per structure, but
mid-structure work is lost on interruption).

## Standing infrastructure (already created — do not recreate)

| Item | Value |
|---|---|
| Account | 784318225426 (root) |
| Region | us-east-2 (CLI default set) |
| G-vCPU quota (L-DB2E81BA) | **96** = 2× g5.12xlarge — granted, do not re-file |
| Key pair | `mlip-md-key` → `~/.ssh/mlip-md-key.pem` (this Windows machine) |
| Security group | `sg-0d2f8bde6b76c361d` (SSH from <YOUR-HOME-IP>/32 only) |
| AMI | latest DL Base OSS NVIDIA GPU AMI Ubuntu 22.04, resolved via SSM at launch |

If your home IP changes, SSH will time out — refresh the rule:
`aws ec2 authorize-security-group-ingress --group-id sg-0d2f8bde6b76c361d --protocol tcp --port 22 --cidr <new-ip>/32 --region us-east-2`

## Never-run-twice design

`aws/md_queue_runner.py` keeps a file ledger in `data/features/md_runs/`:
one `<id>.json` per completed structure (written atomically on completion),
`<id>.claim` while running (atomic create arbitrates between the 4 GPU
workers), `<id>.failed` on error. Workers skip anything done/claimed/failed.
The **pilot is `--limit 20` over the same md_worklist.csv** — after it, the
full run automatically has 130 left. `sync_up.ps1` uploads the local ledger
to any new instance; `pull_results.ps1` merges results back per-ID. As long
as you pull before launching a second instance, nothing is ever recomputed.

Checklist at any time (works locally, no ML deps):
```
python aws\md_queue_runner.py --status
python aws\md_queue_runner.py --status --limit 20     # pilot view
```

## Measured throughput (A10G, MACE-MP-0 medium, 2026-07-15 probe)

float64: 2257 ms/step at 1156 atoms → **69 h/structure — infeasible**.
float32: 396 ms/step (~0.34 ms/atom/step, ~60 ms/step floor) → **default**.
Disordered structures bypass the 400-atom cap (occupancy expansion happens
before the cap), so cells range 112–1156 atoms across the pilot. Census-based
projection: pilot ≈ **57 GPU-h → ~14–15 h wall on 4 GPUs, ≈ $85**. Full 150 at
the same mix ≈ **430 GPU-h → ~2.2 d on 2 instances, ≈ $610 total** — well above
the README's original 2-GPU-day guess; recheck against actual pilot wall times.

## Phase 1 — Pilot (20 structures, ~14–15 h, ≈ $85)

- [ ] `.\aws\launch_instance.ps1` → note instance id + IP
- [ ] `.\aws\sync_up.ps1 -Ip <ip>`
- [ ] SSH in; `bash ~/ionic_conductivity/aws/bootstrap.sh` (~10 min; verify
      `cuda available: True | devices: 4`)
- [x] **Throughput probe** — done 2026-07-15, see table above; float32 is now
      the runner default
- [ ] `~/ionic_conductivity/aws/run_all_gpus.sh --limit 20`
- [ ] Monitor: `tail -f logs/gpu*.log`, `python aws/md_queue_runner.py --status --limit 20`
- [ ] When done: from Windows `.\aws\pull_results.ps1 -Ip <ip>`
- [ ] **TERMINATE THE INSTANCE** (bills until you do):
      `aws ec2 terminate-instances --instance-ids <id> --region us-east-2`
- [ ] Validate physics vs literature anchors (LLZO Eₐ≈0.30 eV, LGPS≈0.25 eV,
      argyrodite≈0.33 eV — within ~0.1 eV) before committing to the full run
- [ ] Commit `data/features/md_runs/*.json` to git (the ledger is the backup)

## Phase 2 — Full run (remaining ~130, ~434 GPU-h heuristic ≈ $600 at g5
##            rates BEFORE cueq savings; re-quote with --exact + cueq)

- [ ] Pull + commit all pilot results first (ledger current = no re-runs)
- [ ] `python aws\make_shards.py --shards 2` (or `--exact` on an instance for
      real supercell sizes) → `aws/shards/shard{0,1}.txt`, cost-balanced
- [ ] `.\aws\launch_instance.ps1 -Count 2` (quota allows 2; consider
      `-InstanceType g6e.12xlarge` — see speedups section)
- [ ] `.\aws\sync_up.ps1 -Ip <ip>` **for each instance** (ships ledger +
      shard files; pilot IDs skipped automatically)
- [ ] Instance i: `./aws/run_all_gpus.sh --ids-file aws/shards/shard<i>.txt`
      — disjoint ids-files make cross-instance duplication impossible;
      the watchdog kills hung structures automatically (`.failed` + Discord ❌)
- [ ] Pull results from BOTH instances periodically (`pull_results.ps1` merges)
- [ ] `--status` until pending=0; investigate `.failed` (retry with
      `--retry-failed` after fixing; some disordered CIFs may legitimately fail)
- [ ] TERMINATE all instances; confirm none left:
      `aws ec2 describe-instances --filters Name=instance-state-name,Values=running --region us-east-2`
- [ ] `python aws\md_queue_runner.py --merge` → `data/features/md_results.csv`
- [ ] Feed into Layer 2 physics base + L3 residual (engine-architecture.md)

## Cost table (revised after measured probe, fp32)

| Run | Wall clock | Cost |
|---|---|---|
| Pilot (20) on 1 instance, 4 GPUs | ~14–15 h | ~$85 |
| Full remaining 130 on 1 instance | ~3.9 d | ~$530 |
| Full remaining 130 on 2 instances | ~2.0 d | ~$530 |

Cheaper knobs if that's too much: `--prod-ps 25` halves everything (noisier
D fit), or drop `--temps` to 3 (−25%). Decide after seeing pilot MSD R².

## Speedups queued for FUTURE runs (not applied to the in-flight pilot)

1. **cuEquivariance — IMPLEMENTED** (per-structure). MEASURED on A10G fp32
   (2026-07-15, instance 2): 112 atoms 0.77× (SLOWER), 331 atoms 1.39×,
   576 atoms 2.46×. The runner picks per structure: cueq only when the MD
   supercell ≥ `--cueq-min-atoms` (default 200), plain kernels below, with
   automatic fallback if the packages are missing. bootstrap.sh installs the
   packages. Result JSONs record `cueq: true/false` + `n_md_atoms` for audit.
2. **g6e.12xlarge (4× L40S)** instead of g5.12xlarge: ~2–3× faster fp32 at
   $10.49/hr vs $5.67 — roughly cost-neutral, halves wall-clock, and counts
   against the SAME G-instance vCPU quota (also 48 vCPUs/instance):
   `.\aws\launch_instance.ps1 -InstanceType g6e.12xlarge`
   Combined with cueq, the full-run estimate could drop from ~$530/2 d to
   very roughly ~$300/1 d — validate on real throughput first.
3. **Cost-balanced sharding** for the full 130: shard by estimated GPU-hours
   (atoms × steps), not row order — the pilot's 10/10 row split left one
   instance with a 12 h tail while the other idles.
4. **Per-structure watchdog — IMPLEMENTED**: each structure now runs in its
   own child process (`--single`); the parent kills it after
   `--watchdog-mult` (default 4×) of the atoms-based estimate (min 2 h),
   writes `<id>.failed`, posts a ❌ embed, and moves on. The parent also
   heartbeats its `.claim` every 30 s, so `--stale-hours` dropped 12→3
   (a live 12 h structure previously came within 6 min of being stolen).
   Motivation: pilot had 2/20 structures wedge silently for ~9 h.
5. **Temperature ladder by family**: 600–1200 K destabilized perovskite gwu
   (Eₐ=−1.45), anti-perovskite 4p7 (Eₐ=−0.44) and hung hydride liv_718 +
   argyrodite ywe. Lower-temp retry (500–950 K) validation pending — if it
   fixes them, use lower ladders for perovskites/hydrides/argyrodites in the
   full run (the worklist has many argyrodites).
6. **icet SQS supercells — IMPLEMENTED** (`aws/sqs_prep.py`, on by default,
   `--no-sqs` to disable, `--sqs-steps` MC length): split-site merge
   (same-species partial sites <0.85 Å collapse to centroid — this alone
   rescued ywe, whose double-filled 48h Li pair at 0.69 Å caused the hang)
   → icet SQS with unique-placeholder relabeling per sublattice (works
   around icet's "same element on multiple active sublattices" limitation,
   which EVERY multi-site Li conductor triggers) → fallback to the random
   approximant on any failure. Result JSONs record `supercell_method`
   (ordered / sqs / random / random-fallback). Verified on 7 pilot CIFs:
   all SQS or ordered, dmin ≥ 1.9 Å, 3–13 s each. A/B vs random
   approximant (de5, elz, t3k + ywe rescue): results pending.
