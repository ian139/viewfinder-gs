#!/usr/bin/env bash
# Local driver: rent a Colab GPU, run the perf-gs smoke test, fetch the result,
# and ALWAYS release the VM.   Usage: colab/run_smoke.sh [T4|L4|A100]
set -uo pipefail
cd "$(dirname "$0")/.."
GPU="${1:-T4}"
S="vf-smoke-$(echo "$GPU" | tr 'A-Z' 'a-z')"
OUTDIR="outputs/colab/$S"; mkdir -p "$OUTDIR"
BUNDLE="$(colab/bundle.sh "$OUTDIR/vf_bundle.tgz")"
cleanup() { echo "[smoke] stopping $S"; colab stop -s "$S" </dev/null >/dev/null 2>&1 || true; }
trap cleanup EXIT

echo "[smoke] allocating $GPU session $S"
colab new -s "$S" --gpu "$GPU" </dev/null || exit 1
colab upload -s "$S" "$BUNDLE" /content/vf_bundle.tgz </dev/null || exit 1
colab upload -s "$S" colab/vm_setup.sh /content/vm_setup.sh </dev/null || exit 1

echo "[smoke] VM setup (Vulkan, perf-gs, scenes)"
printf '%%%%bash\nbash /content/vm_setup.sh\n' | colab exec --timeout 1800 -s "$S" 2>&1 | tee "$OUTDIR/setup.log"
if grep -q VULKAN_FAILED "$OUTDIR/setup.log"; then echo "[smoke] RESULT: Vulkan unavailable on $GPU"; exit 42; fi
grep -q SETUP_DONE "$OUTDIR/setup.log" || { echo "[smoke] setup did not finish"; exit 1; }

echo "[smoke] running episodes"
colab exec --timeout 1800 -s "$S" -f colab/smoke_check.py 2>&1 | tee "$OUTDIR/smoke.log"
grep '^SMOKE_RESULT=' "$OUTDIR/smoke.log" | sed 's/^SMOKE_RESULT=//' > "$OUTDIR/result.json"
echo "[smoke] result -> $OUTDIR/result.json"
