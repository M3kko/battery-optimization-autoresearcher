#!/usr/bin/env python3
"""md_queue_runner.py — checkpointed, multi-worker-safe queue for MLIP-MD runs.

Wraps the physics in mlip_md_pilot.py with a file-based queue so that:
  * every structure is computed AT MOST ONCE, even with 4+ workers running
    concurrently (one per GPU) — atomic .claim files arbitrate;
  * completed work survives crashes/restarts — each result is its own JSON in
    data/features/md_runs/, written the moment the structure finishes;
  * the 20-structure pilot and the full 150 run share ONE ledger: the pilot is
    just `--limit 20` over md_worklist.csv, and the full run later skips
    anything already done.

Queue states (files in data/features/md_runs/):
    <id>.json    done      (result + provenance)
    <id>.claim   running   (holds worker tag, host, start time)
    <id>.failed  failed    (error text; skipped unless --retry-failed)
    none         pending

USAGE (on the GPU instance, one process per GPU):
    CUDA_VISIBLE_DEVICES=0 python aws/md_queue_runner.py --gpu-tag 0 --limit 20
    # ... see aws/run_all_gpus.sh which launches all 4

    python aws/md_queue_runner.py --status          # checklist (no ML deps needed)
    python aws/md_queue_runner.py --merge           # md_runs/*.json -> md_results.csv
"""
import os, sys, json, csv, time, glob, socket, argparse

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # ionic_conductivity/
RUNS = os.path.join(BASE, "data", "features", "md_runs")
WORKLIST = os.path.join(BASE, "data", "features", "md_worklist.csv")
CIF_DIRS = [
    "data/raw/test_cifs/test_randomized_cifs",
    "data/raw/train_cifs/train_randomized_cifs",
    "data/cifs/training",
    "data/raw/cifs",
]
RESULT_KEYS = ["Ea", "D0", "logsigma", "arr_r2", "sigma300"]


def load_worklist(path, limit=None, offset=0, ids_file=None):
    """Rows [offset, offset+limit), optionally filtered to the ids in ids_file
    (one id per line — the cost-balanced sharding mechanism). Disjoint shards
    let multiple INSTANCES split the worklist (claims only arbitrate within
    one machine's filesystem)."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if ids_file:
        with open(ids_file) as f:
            order = [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]
        by_id = {r["id"]: r for r in rows}
        # PRESERVE the ids-file order — make_shards writes longest-first (LPT)
        # so the big structures start immediately and the tail stays short
        rows = [by_id[i] for i in order if i in by_id]
    rows = rows[offset:]
    return rows[:limit] if limit else rows


def build_cif_index():
    idx = {}
    for dd in CIF_DIRS:
        for p in glob.glob(os.path.join(BASE, dd, "*.cif")):
            idx.setdefault(os.path.splitext(os.path.basename(p))[0], p)
    return idx


def notify(msg=None, embed=None):
    """Post a progress message/embed to Discord. URL from DISCORD_WEBHOOK_URL
    env var or aws/webhook_url.txt (git-ignored). Never raises — best-effort."""
    url = os.environ.get("DISCORD_WEBHOOK_URL", "").strip()
    if not url:
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "webhook_url.txt")
        if os.path.exists(p):
            with open(p) as f:
                url = f.read().strip()
    if not url:
        return
    payload = {}
    if msg:
        payload["content"] = msg[:1900]
    if embed:
        payload["embeds"] = [embed]
    try:
        import urllib.request
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", "User-Agent": "md-queue-runner"})
        urllib.request.urlopen(req, timeout=10)
    except Exception:
        pass


# ── queue primitives ──────────────────────────────────────────────────────────
def paths(sid):
    return (os.path.join(RUNS, sid + ".json"),
            os.path.join(RUNS, sid + ".claim"),
            os.path.join(RUNS, sid + ".failed"))


def try_claim(sid, tag, stale_hours):
    """Atomically claim a structure. Returns True if we own it."""
    done, claim, _ = paths(sid)
    if os.path.exists(done):
        return False
    if os.path.exists(claim):
        age_h = (time.time() - os.path.getmtime(claim)) / 3600.0
        if age_h < stale_hours:
            return False
        os.remove(claim)                      # stale claim from a dead worker
    try:
        fd = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w") as f:
        json.dump({"worker": tag, "host": socket.gethostname(),
                   "claimed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, f)
    return True


def release(sid):
    _, claim, _ = paths(sid)
    if os.path.exists(claim):
        os.remove(claim)


# ── worker (parent): claims + watchdog; physics runs in a child process ──────
def supercell_atoms(cif_path, min_len, max_atoms, check_overlap=False):
    """Number of atoms (and Li) the MD supercell will have (no MACE import).
    With check_overlap, also returns the min interatomic distance — pilot
    post-mortem: a double-filled split site (Li–Li at 0.69 Å) produced a
    deterministic neighbour-list hang."""
    sys.path.insert(0, BASE)
    from pymatgen.io.cif import CifParser
    from mlip_md_pilot import to_md_atoms
    atoms, _ = to_md_atoms(CifParser(cif_path).get_structures(primitive=False)[0],
                           min_len=min_len, max_atoms=max_atoms)
    if not check_overlap:
        return len(atoms)
    import numpy as np
    d = atoms.get_all_distances(mic=True)
    np.fill_diagonal(d, np.inf)
    n_li = atoms.get_chemical_symbols().count("Li")
    return len(atoms), float(d.min()), n_li


def estimate_seconds(n_atoms, args):
    """Wall-time estimate from measured A10G fp32 throughput (~0.35 ms/atom/step,
    ~60 ms/step floor). Used only for the watchdog budget, so conservative."""
    steps = len(args.temps) * (args.equil_ps + args.prod_ps) * 1000 / 2.0
    return max(n_atoms * 0.35e-3, 0.06) * steps


def worker(args):
    """Parent loop: claim → spawn child (--single) → watchdog + claim refresh.
    A hung or bloated MD can always be killed because it lives in its own
    process; the pilot lost ~9 idle hours to two wedged in-process runs."""
    import subprocess
    os.makedirs(RUNS, exist_ok=True)
    rows = load_worklist(args.worklist, args.limit, args.offset, args.ids_file)
    cifs = build_cif_index()
    tag = args.gpu_tag if args.gpu_tag is not None else str(os.getpid())
    logdir = os.path.join(BASE, "logs")
    os.makedirs(logdir, exist_ok=True)

    n_done = 0
    for w in rows:
        sid = w["id"]
        done, claim, failed = paths(sid)
        if os.path.exists(failed) and not args.retry_failed:
            continue
        if sid not in cifs:
            continue
        if not try_claim(sid, tag, args.stale_hours):
            continue
        print(f"[worker {tag}] {sid}  {w.get('composition','?')}  ({w.get('family','?')})",
              flush=True)
        try:
            n_atoms, dmin, n_li = supercell_atoms(cifs[sid], args.min_len,
                                                  args.max_atoms, check_overlap=True)
            if dmin < 0.5:
                # child's split-site merge + SQS may still fix this; just flag it
                print(f"[worker {tag}] {sid}  WARNING dmin={dmin:.2f} A in random "
                      f"approximant — relying on SQS/merge in child", flush=True)
            # budget must cover the child's Li-aware upsizing + prod boost
            est_atoms = n_atoms
            if 0 < n_li < 24:
                import math
                est_atoms = min(n_atoms * math.ceil(24 / n_li), 800)
            budget = args.watchdog_mult * estimate_seconds(est_atoms, args)
            if n_li < 32:
                budget *= 2                      # child doubles prod_ps for low Li
            budget = max(budget, 7200)
            print(f"[worker {tag}] {sid}  ~{n_atoms} atoms ({n_li} Li), "
                  f"dmin={dmin:.2f} A, watchdog budget {budget/3600:.1f} h",
                  flush=True)
            cmd = [sys.executable, os.path.abspath(__file__), "--single", sid,
                   "--worklist", args.worklist, "--device", args.device,
                   "--model", args.model, "--dtype", args.dtype,
                   "--gpu-tag", str(tag),
                   "--cueq-min-atoms", str(args.cueq_min_atoms),
                   "--equil-ps", str(args.equil_ps), "--prod-ps", str(args.prod_ps),
                   "--max-atoms", str(args.max_atoms), "--min-len", str(args.min_len),
                   "--sqs-steps", str(args.sqs_steps),
                   "--temps"] + [str(t) for t in args.temps]
            if not args.cueq:
                cmd.append("--no-cueq")
            if not args.sqs:
                cmd.append("--no-sqs")
            errpath = os.path.join(logdir, f"single_{sid}.err")
            with open(errpath, "w") as errf:
                p = subprocess.Popen(cmd, stderr=errf)
            deadline = time.time() + budget
            rc = None
            while True:
                rc = p.poll()
                if rc is not None:
                    break
                if time.time() > deadline:
                    p.kill(); p.wait()
                    rc = "watchdog"
                    break
                time.sleep(30)
                if os.path.exists(claim):
                    os.utime(claim, None)      # heartbeat: claim age ≈ liveness
            if os.path.exists(done):
                n_done += 1
            else:
                if rc == "watchdog":
                    msg = (f"WatchdogTimeout: killed after {budget/3600:.1f} h "
                           f"({n_atoms} atoms) — likely MD blowup/hang")
                else:
                    tail = ""
                    if os.path.exists(errpath):
                        with open(errpath, errors="replace") as f:
                            tail = f.read()[-400:].strip()
                    msg = f"child exit {rc}: {tail or 'no stderr'}"
                with open(failed, "w") as f:
                    f.write(msg + "\n")
                print(f"[worker {tag}] {sid}  FAILED: {msg[:120]}", flush=True)
                notify(embed={
                    "title": f"❌ {sid} — {w.get('composition', '')} FAILED",
                    "color": 0xE74C3C,
                    "description": f"`{msg[:300]}`",
                    "footer": {"text": f"gpu{tag} @ {socket.gethostname()} · "
                                       "retry later with --retry-failed"},
                })
        except Exception as e:
            with open(failed, "w") as f:
                f.write(f"{type(e).__name__}: {e}\n")
            print(f"[worker {tag}] {sid}  FAILED (pre-MD): {type(e).__name__}: "
                  f"{str(e)[:80]}", flush=True)
        finally:
            release(sid)
    print(f"[worker {tag}] queue drained — {n_done} structures completed this session.",
          flush=True)
    n_all = sum(1 for x in rows if os.path.exists(paths(x["id"])[0]))
    notify(embed={
        "title": f"🏁 worker gpu{tag} drained its queue",
        "color": 0x3498DB,
        "description": f"{n_done} done this session · shard total "
                       f"{n_all}/{len(rows)} complete",
        "footer": {"text": socket.gethostname()},
    })


# ── child (--single): runs ONE structure, writes its JSON, then exits ─────────
def load_calc(args, n_atoms):
    """cuEquivariance only pays off on big cells (measured A10G fp32:
    112 atoms 0.77x, 331 atoms 1.39x, 576 atoms 2.46x) — pick per structure."""
    from mace.calculators import mace_mp
    kw = dict(model=args.model, dispersion=False,
              default_dtype=args.dtype, device=args.device)
    if args.cueq and n_atoms >= args.cueq_min_atoms:
        try:
            calc = mace_mp(**kw, enable_cueq=True)
            print(f"[single] cuEquivariance ENABLED ({n_atoms} atoms)", flush=True)
            return calc
        except Exception as e:
            print(f"[single] cueq unavailable ({type(e).__name__}) — plain kernels",
                  flush=True)
    return mace_mp(**kw)


def run_single(args):
    sys.path.insert(0, BASE)
    from pymatgen.io.cif import CifParser
    from mlip_md_pilot import run_structure

    sid = args.single
    rows = load_worklist(args.worklist)
    w = next((r for r in rows if r["id"] == sid), None)
    if w is None:
        sys.exit(f"[single] {sid} not in worklist")
    cifs = build_cif_index()
    done, _, failed = paths(sid)
    tag = args.gpu_tag or "?"

    t0 = time.time()
    s = CifParser(cifs[sid]).get_structures(primitive=False)[0]

    atoms, method = None, "random"
    if args.sqs:
        try:
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            from sqs_prep import build_sqs_atoms
            atoms, method = build_sqs_atoms(s, min_len=args.min_len,
                                            max_atoms=args.max_atoms,
                                            n_steps=args.sqs_steps)
            print(f"[single {sid}] supercell via {method} ({len(atoms)} atoms)",
                  flush=True)
        except Exception as e:
            print(f"[single {sid}] SQS failed ({type(e).__name__}: {str(e)[:100]}) "
                  f"— falling back to random approximant", flush=True)
            atoms, method = None, "random-fallback"
    if atoms is not None:
        import numpy as np
        d = atoms.get_all_distances(mic=True)
        np.fill_diagonal(d, np.inf)
        if d.min() < 0.5:
            raise ValueError(f"overlapping atoms in supercell (dmin={d.min():.2f} A)")
        n_atoms = len(atoms)
        n_li = atoms.get_chemical_symbols().count("Li")
        if n_li == 0:
            # full-run post-mortem (9l3, 6xc): 0-Li supercells burn hours of GPU
            # and cannot yield a Li diffusivity — fail fast instead
            raise ValueError("0 Li in built supercell — cannot measure Li diffusion")
    else:
        n_atoms = supercell_atoms(cifs[sid], args.min_len, args.max_atoms)
        n_li = None
    calc = load_calc(args, n_atoms)
    prod_ps = args.prod_ps
    if n_li is not None and n_li < 32:
        prod_ps = max(prod_ps, 100.0)   # low Li count -> double the statistics
        print(f"[single {sid}] only {n_li} Li — production extended to "
              f"{prod_ps} ps", flush=True)
    md_kw = dict(equil_ps=args.equil_ps, prod_ps=prod_ps, sample_every=20)
    r = run_structure(s, calc, args.temps, md_kw,
                      max_atoms=args.max_atoms, min_len=args.min_len, label=sid,
                      atoms=atoms)
    record = {**w, **{k: r[k] for k in RESULT_KEYS},
              "worker": tag, "host": socket.gethostname(),
              "dtype": args.dtype, "temps": args.temps,
              "prod_ps": prod_ps, "n_md_atoms": n_atoms, "n_md_li": n_li,
              "supercell_method": method,
              "cueq": bool(args.cueq and n_atoms >= args.cueq_min_atoms),
              "wall_s": round(time.time() - t0, 1),
              "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    tmp = done + ".tmp"
    with open(tmp, "w") as f:
        json.dump(record, f, indent=1, default=str)
    os.replace(tmp, done)                              # atomic: done only when complete
    if os.path.exists(failed):
        os.remove(failed)
    print(f"[single {sid}] DONE in {record['wall_s']}s  Ea={r['Ea']:.3f} eV  "
          f"logsigma={r['logsigma']:.2f}", flush=True)
    n_now = len(glob.glob(os.path.join(RUNS, "*.json")))
    notify(embed={
        "title": f"✅ {sid} — {w.get('composition', '')}",
        "color": 0x2ECC71,
        "fields": [
            {"name": "Eₐ", "value": f"{r['Ea']:.3f} eV", "inline": True},
            {"name": "log σ(300K)", "value": f"{r['logsigma']:.2f}", "inline": True},
            {"name": "wall", "value": f"{record['wall_s']/60:.0f} min", "inline": True},
            {"name": "worker", "value": f"gpu{tag} @ {socket.gethostname()}", "inline": True},
            {"name": "done on this host", "value": f"{n_now}", "inline": True},
        ],
        "footer": {"text": f"family: {w.get('family', '?')} · "
                           f"Arrhenius R²={r['arr_r2']:.2f} · "
                           f"cueq={'on' if record['cueq'] else 'off'} ({n_atoms} atoms)"},
    })


# ── status / merge (stdlib only — runnable on any machine) ────────────────────
def status(args):
    rows = load_worklist(args.worklist, args.limit, args.offset, args.ids_file)
    counts = {"done": 0, "running": 0, "failed": 0, "pending": 0}
    lines = []
    for w in rows:
        sid = w["id"]
        done, claim, failed = paths(sid)
        if os.path.exists(done):
            st, extra = "done", ""
            with open(done) as f:
                r = json.load(f)
            extra = f"Ea={float(r['Ea']):.3f}  wall={r.get('wall_s','?')}s  [{r.get('worker','?')}]"
        elif os.path.exists(claim):
            with open(claim) as f:
                c = json.load(f)
            st, extra = "running", f"worker {c.get('worker','?')} since {c.get('claimed_at','?')}"
        elif os.path.exists(failed):
            with open(failed) as f:
                st, extra = "failed", f.read().strip()[:60]
        else:
            st, extra = "pending", ""
        counts[st] += 1
        lines.append((sid, w.get("composition", "?"), st, extra))
    shard = ""
    if args.offset or args.limit:
        shard = f" (rows {args.offset + 1}-{args.offset + len(rows)})"
    print(f"\n  MD QUEUE — {args.worklist}{shard}")
    print("  " + "  ".join(f"{k}:{v}" for k, v in counts.items()))
    print("  " + "-" * 76)
    for sid, comp, st, extra in lines:
        print(f"  {sid:<8} {comp:<28} {st:<8} {extra}")
    print()


def merge(args):
    files = sorted(glob.glob(os.path.join(RUNS, "*.json")))
    if not files:
        print("  nothing to merge — no *.json in", RUNS); return
    records = []
    for p in files:
        with open(p) as f:
            records.append(json.load(f))
    cols = list(records[0].keys())
    for r in records:
        for k in r:
            if k not in cols:
                cols.append(k)
    out = os.path.join(BASE, "data", "features", "md_results.csv")
    with open(out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader(); wr.writerows(records)
    print(f"  merged {len(records)} results -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worklist", default=WORKLIST)
    ap.add_argument("--limit", type=int, default=None,
                    help="take N worklist rows (after --offset)")
    ap.add_argument("--offset", type=int, default=0,
                    help="skip the first N rows — use disjoint offset/limit "
                         "shards to split work across multiple instances")
    ap.add_argument("--ids-file", dest="ids_file", default=None,
                    help="only process worklist ids listed in this file "
                         "(one per line) — cost-balanced sharding")
    ap.add_argument("--single", default=None, metavar="ID",
                    help="INTERNAL: run one structure in this process "
                         "(spawned by the parent worker)")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--gpu-tag", dest="gpu_tag", default=None,
                    help="label for this worker in the ledger (e.g. the GPU index)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--model", default="medium")
    ap.add_argument("--dtype", default="float32", choices=["float64", "float32"],
                    help="MACE precision. float32 measured 396 ms/step vs 2257 for "
                         "float64 on A10G (1156 atoms) — fp64 is infeasible there")
    ap.add_argument("--temps", type=int, nargs="+", default=[600, 800, 1000, 1200])
    ap.add_argument("--equil-ps", type=float, default=5.0, dest="equil_ps")
    ap.add_argument("--prod-ps", type=float, default=50.0, dest="prod_ps")
    ap.add_argument("--max-atoms", type=int, default=400, dest="max_atoms")
    ap.add_argument("--min-len", type=float, default=10.0, dest="min_len")
    ap.add_argument("--no-cueq", action="store_false", dest="cueq", default=True,
                    help="disable cuEquivariance acceleration (on by default; "
                         "falls back automatically if not installed)")
    ap.add_argument("--cueq-min-atoms", type=int, default=200, dest="cueq_min_atoms",
                    help="use cueq only for supercells at least this large "
                         "(measured: slower below ~200 atoms on A10G)")
    ap.add_argument("--no-sqs", action="store_false", dest="sqs", default=True,
                    help="disable icet SQS supercells (falls back to the "
                         "pilot's random disorder approximant)")
    ap.add_argument("--sqs-steps", type=int, default=10000, dest="sqs_steps",
                    help="icet SQS Monte Carlo steps (CPU, ~minutes)")
    ap.add_argument("--watchdog-mult", type=float, default=4.0, dest="watchdog_mult",
                    help="kill a structure after this multiple of its "
                         "estimated wall time (min 2 h)")
    ap.add_argument("--retry-failed", action="store_true", dest="retry_failed")
    ap.add_argument("--stale-hours", type=float, default=3.0, dest="stale_hours",
                    help="reclaim .claim files older than this; live parents "
                         "refresh their claim every 30 s, so 3 h is generous")
    args = ap.parse_args()

    os.makedirs(RUNS, exist_ok=True)
    if args.status:
        status(args)
    elif args.merge:
        merge(args)
    elif args.single:
        run_single(args)
    else:
        worker(args)


if __name__ == "__main__":
    main()
