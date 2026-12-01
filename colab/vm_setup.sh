#!/usr/bin/env bash
# Runs ON the Colab VM. Installs a working Vulkan stack for the NVIDIA GPU,
# perf-gs (pinned), viewfinder-gs (from the uploaded bundle), and the scenes.
# Idempotent: safe to re-run on the same VM.
set -euo pipefail

PERF_GS_COMMIT="${PERF_GS_COMMIT:-fa3a42e}"
ROOT=/content/vf
SCENE_SETS="${SCENE_SETS:-tandt}"   # "tandt" or "tandt db"

log() { echo "[vm_setup] $*"; }

log "GPU:"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

# ---------------------------------------------------------------- Vulkan ---
export DEBIAN_FRONTEND=noninteractive
if ! command -v vulkaninfo >/dev/null 2>&1; then
  log "installing Vulkan loader + tools"
  apt-get -qq update
  apt-get -qq install -y libvulkan1 vulkan-tools >/dev/null
fi

icd_ok() { vulkaninfo --summary 2>/dev/null | grep -qi "NVIDIA"; }

if ! icd_ok; then
  # Colab ships the NVIDIA userspace driver under /usr/lib64-nvidia but no
  # Vulkan ICD manifest. Point the loader at libGLX_nvidia if it exists.
  GLX="$(ls /usr/lib64-nvidia/libGLX_nvidia.so.0 /usr/lib/x86_64-linux-gnu/libGLX_nvidia.so.0 2>/dev/null | head -1 || true)"
  if [ -n "$GLX" ]; then
    log "writing NVIDIA ICD manifest -> $GLX"
    mkdir -p /etc/vulkan/icd.d
    cat > /etc/vulkan/icd.d/nvidia_icd.json <<EOF
{"file_format_version":"1.0.0","ICD":{"library_path":"$GLX","api_version":"1.3.0"}}
EOF
  fi
fi

if ! icd_ok; then
  # Fallback: install the GL/Vulkan userspace package that matches the
  # running kernel driver exactly (major.minor.patch must match).
  DRV="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
  MAJOR="${DRV%%.*}"
  log "no NVIDIA Vulkan device yet; trying libnvidia-gl-$MAJOR ($DRV)"
  apt-get -qq install -y "libnvidia-gl-$MAJOR=$DRV-*" >/dev/null 2>&1 \
    || apt-get -qq install -y "libnvidia-gl-$MAJOR" >/dev/null 2>&1 || true
  if [ -f /usr/share/vulkan/icd.d/nvidia_icd.json ]; then
    export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
  fi
fi

if icd_ok; then
  log "Vulkan OK:"
  vulkaninfo --summary 2>/dev/null | grep -E "deviceName|apiVersion|driverVersion" | head -6
else
  log "VULKAN_FAILED"
  vulkaninfo --summary 2>&1 | tail -20 || true
  exit 42
fi

# --------------------------------------------------------------- Python ---
mkdir -p "$ROOT"
if [ -f /content/vf_bundle.tgz ]; then
  log "unpacking code bundle"
  tar -xzf /content/vf_bundle.tgz -C "$ROOT"
fi
if [ ! -d "$ROOT/third_party/perf-gs/.git" ]; then
  log "cloning perf-gs @ $PERF_GS_COMMIT"
  git clone -q https://github.com/electronicarts/perf-gs.git "$ROOT/third_party/perf-gs"
  git -C "$ROOT/third_party/perf-gs" checkout -q "$PERF_GS_COMMIT"
fi
log "pip install (perf-gs + viewfinder-gs[rl])"
cd "$ROOT"
pip install -q -e third_party/perf-gs -e ".[rl]" 2>&1 | tail -5
python - <<'PY' || { echo "[vm_setup] IMPORT_FAILED"; exit 43; }
import slangpy, trainer, viewfinder_gs, torch, sb3_contrib
print("[vm_setup] imports OK: slangpy", slangpy.__version__, "torch", torch.__version__)
PY

# --------------------------------------------------------------- scenes ---
for s in $SCENE_SETS; do
  log "downloading scene set: $s"
  python third_party/perf-gs/scripts/data/download_tandt_db.py --set "$s" --dest datasets 2>&1 | tail -2
done
ls datasets/*/
mkdir -p "$ROOT/outputs/hc"
log "SETUP_DONE"
