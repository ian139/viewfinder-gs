"""Sweep final-reconstruction settings on a fixed view set (local or VM)."""
from __future__ import annotations

import itertools
import json
import os
import sys

import numpy as np

ROOT = os.environ.get("VF_ROOT") or ("/content/vf" if os.path.isdir("/content/vf") else os.getcwd()); os.chdir(ROOT)
for p in ("src", "third_party/perf-gs/src"):
    sys.path.insert(0, os.path.join(ROOT, p))
from viewfinder_gs.core import SceneBundle
from viewfinder_gs.core.recon import reconstruct

cfg = json.loads(os.environ.get("VF_CFG") or (sys.argv[1] if len(sys.argv) > 1 and sys.argv[1].startswith("{") else "{}"))
scene = SceneBundle.load(cfg.get("scene", "datasets/tandt/truck"))
cand = np.array(scene.candidate_indices)
n = cfg.get("n", 30)
views = cfg.get("views") or list(map(int, cand[np.linspace(0, len(cand) - 1, n).astype(int)]))
grid = cfg.get("grid", {})
keys = sorted(grid)
for combo in itertools.product(*[grid[k] for k in keys]):
    kw = dict(zip(keys, combo))
    r = reconstruct(scene, views, **kw)
    print("SWEEP=" + json.dumps({"scene": scene.name, "n": len(views), **kw, "psnr": round(r.psnr, 3),
          "ssim": round(r.ssim, 4), "worst": round(r.worst_psnr, 2), "gauss": r.n_gaussians, "s": round(r.seconds, 1)}), flush=True)
