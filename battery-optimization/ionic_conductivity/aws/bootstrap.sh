#!/usr/bin/env bash
# bootstrap.sh — one-time environment setup on the GPU instance.
# Run as ubuntu@ after sync_up.ps1 has copied the project to ~/ionic_conductivity.
set -euo pipefail

sudo apt-get update -y
sudo apt-get install -y python3-venv python3-pip

python3 -m venv "$HOME/mlip-venv"
source "$HOME/mlip-venv/bin/activate"
pip install -U pip
# mace-torch pulls in torch (CUDA 12 wheels by default on Linux)
pip install mace-torch pymatgen pandas

# cuEquivariance: NVIDIA fused kernels for MACE, typically 1.5-3x faster MD.
# Best-effort — the runner falls back to plain kernels if this fails.
pip install cuequivariance cuequivariance-torch cuequivariance-ops-torch-cu12 \
    || echo "WARNING: cuEquivariance install failed — runner will fall back to plain kernels"

# icet: proper SQS supercells for disordered structures (runner falls back
# to the random approximant if missing)
pip install icet \
    || echo "WARNING: icet install failed — runner will use random disorder approximants"

echo "── GPU check ──────────────────────────────────────────────"
nvidia-smi --query-gpu=index,name,memory.total --format=csv
python - <<'PY'
import torch
print("torch", torch.__version__, "| cuda available:", torch.cuda.is_available(),
      "| devices:", torch.cuda.device_count())
PY

echo "── pre-downloading MACE-MP-0 medium weights ───────────────"
python - <<'PY'
from mace.calculators import mace_mp
mace_mp(model="medium", device="cpu")
print("MACE model cached OK")
try:
    import cuequivariance, cuequivariance_torch
    print("cuEquivariance importable — workers will run accelerated")
except ImportError as e:
    print(f"cuEquivariance NOT available ({e}) — workers fall back to plain kernels")
PY

echo "bootstrap complete — next: aws/run_all_gpus.sh --limit 20"
