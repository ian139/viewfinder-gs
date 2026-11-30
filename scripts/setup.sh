#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "==> Setting up viewfinder-gs in $REPO_ROOT"

# 1. Clone electronicarts/perf-gs if not already present
if [ ! -d "third_party/perf-gs" ]; then
  echo "==> Cloning electronicarts/perf-gs into third_party/perf-gs..."
  mkdir -p third_party
  git clone https://github.com/electronicarts/perf-gs.git third_party/perf-gs
else
  echo "==> Found existing third_party/perf-gs"
fi

# 2. Create Python 3.11 virtual environment (.venv)
if command -v uv >/dev/null 2>&1; then
  if [ ! -d ".venv" ]; then
    echo "==> Creating .venv (Python 3.11) with uv..."
    uv venv --python 3.11 .venv
  else
    echo "==> Using existing .venv"
  fi
  echo "==> Installing third_party/perf-gs[dev] and viewfinder-gs[rl,dev] with uv..."
  uv pip install --python .venv/bin/python -e "third_party/perf-gs[dev]" -e ".[rl,dev]"
else
  PYTHON_BIN="${PYTHON_BIN:-python3.11}"
  if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    PYTHON_BIN="python3"
  fi
  if [ ! -d ".venv" ]; then
    echo "==> Creating .venv with $PYTHON_BIN..."
    "$PYTHON_BIN" -m venv .venv
  else
    echo "==> Using existing .venv"
  fi
  echo "==> Installing third_party/perf-gs[dev] and viewfinder-gs[rl,dev] with pip..."
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/python -m pip install -e "third_party/perf-gs[dev]" -e ".[rl,dev]"
fi

cat <<'EOF'

==> Setup complete!

Next steps:
  1. (macOS Apple Silicon only) Ensure Vulkan / MoltenVK is installed:
       brew install molten-vk vulkan-loader

  2. Download starter COLMAP scenes (Tanks & Temples: truck, train; Deep Blending: playroom, drjohnson):
       .venv/bin/python third_party/perf-gs/scripts/data/download_tandt_db.py --set tandt --dest datasets
       .venv/bin/python third_party/perf-gs/scripts/data/download_tandt_db.py --set db --dest datasets

  3. Launch the interactive capture coach & live 3DGS UI:
       # CPU synthetic ring (works immediately without downloading scenes):
       .venv/bin/viewfinder-ui

       # Real Vulkan GPU 3DGS on a downloaded COLMAP scene:
       .venv/bin/viewfinder-ui --scene datasets/tandt/truck --backend perf-gs --models-dir outputs/models

  4. Run the CPU-only test suite:
       .venv/bin/pytest -m "not gpu" -v
EOF
