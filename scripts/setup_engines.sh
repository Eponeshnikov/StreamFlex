#!/usr/bin/env bash
# Verify the alternative propagation engines in the project's single uv env.
#
# All engines live in the main StreamFlex environment (see pyproject.toml):
#   differt[plotly], jax[cuda12], witwin-channel, witwin-maxwell, torch.
# `uv sync` installs them; the workers still run in a one-shot child process
# (same interpreter) so JAX and torch never share one CUDA context.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

uv sync --all-groups

PY="$ROOT/.venv/bin/python"

"$PY" - <<'PY'
import importlib.metadata as md

for package in (
    "differt",
    "jax",
    "torch",
    "witwin-channel",
    "witwin-maxwell",
    "sionna-rt",
):
    print(f"{package:16s} {md.version(package)}")
PY

# Separate processes: importing JAX and torch together creates two CUDA
# contexts, which is exactly what the workers avoid.
"$PY" -c "import jax; print('jax devices:', [str(d) for d in jax.devices()])"
"$PY" -c "import torch; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available())"
"$PY" -c "from witwin.channel import build_info; print('witwin:', build_info())"
