"""Hill-climb final-reconstruction settings for sparse captures (local or VM).

Objective per config = mean over (scene, seed) of  psnr + 0.5 * worst_view_psnr
at N photos chosen by a fixed selector. Prints HCR=<json> per evaluation and
keeps a running best. Config via VF_CFG / argv json:
  {"scenes": [...], "n": 20, "selector": "kmeans", "seeds": [0], "steps": 40, "seed": 0}
"""
from __future__ import annotations

import json
import os
import random
import sys

ROOT = os.environ.get("VF_ROOT") or ("/content/vf" if os.path.isdir("/content/vf") else os.getcwd()); os.chdir(ROOT)
for p in ("src", "third_party/perf-gs/src", "colab"):
    sys.path.insert(0, os.path.join(ROOT, p))
from select_eval import pick_views

from viewfinder_gs.core import SceneBundle
from viewfinder_gs.core.recon import reconstruct

SPACE = {
    "iters": [2000, 3000, 5000, 7000],
    "grad_thresh": [0.0015, 0.003, 0.005, 0.008],
    "densify_frac": [0.3, 0.5, 0.7],
    "densify_every": [50, 100, 200],
    "sh_degree": [0, 1],
    "prune_scale3d": [0.03, 0.05, 0.1, 0.2],
    "min_track": [2, 3],
    "ssim_weight": [0.2, 0.4, 0.6],
    "max_splats": [100000, 200000, 300000],
}
START = {"iters": 7000, "grad_thresh": 0.005, "densify_frac": 0.7, "densify_every": 200,
         "sh_degree": 0, "prune_scale3d": 0.1, "min_track": 2, "ssim_weight": 0.4}

cfg = json.loads(os.environ.get("VF_CFG") or (sys.argv[1] if len(sys.argv) > 1 else "{}"))
rng = random.Random(cfg.get("seed", 0))
scenes = [SceneBundle.load(s) for s in cfg.get("scenes", ["datasets/tandt/truck", "datasets/db/playroom"])]
n, seeds = cfg.get("n", 20), cfg.get("seeds", [0])
views = {(s.name, k): pick_views(s, cfg.get("selector", "coverage"), n, k) for s in scenes for k in seeds}


def evaluate(c: dict) -> dict:
    rows = []
    for s in scenes:
        for k in seeds:
            r = reconstruct(s, views[(s.name, k)], seed=k, **c)
            rows.append({"scene": s.name, "seed": k, "psnr": r.psnr, "ssim": r.ssim, "worst": r.worst_psnr})
    obj = sum(x["psnr"] + 0.5 * x["worst"] for x in rows) / len(rows)
    return {"obj": round(obj, 3), "rows": [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in x.items()} for x in rows]}


best = dict(START, **cfg.get("start", {}))
best_res = evaluate(best)
print("HCR=" + json.dumps({"step": 0, "accept": True, "cfg": best, **best_res}), flush=True)
seen = {json.dumps(best, sort_keys=True)}
for step in range(1, cfg.get("steps", 40) + 1):
    cand = dict(best)
    for key in rng.sample(sorted(SPACE), k=rng.choice([1, 1, 2])):
        cand[key] = rng.choice([v for v in SPACE[key] if v != cand[key]])
    sig = json.dumps(cand, sort_keys=True)
    if sig in seen:
        continue
    seen.add(sig)
    res = evaluate(cand)
    acc = res["obj"] > best_res["obj"] + 0.05
    if acc:
        best, best_res = cand, res
    print("HCR=" + json.dumps({"step": step, "accept": acc, "cfg": cand, **res}), flush=True)
print("HCR_BEST=" + json.dumps({"cfg": best, **best_res}), flush=True)
