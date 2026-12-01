"""Calibrate the 'you can stop now' signal (runs locally or on a VM).

For each validation selection (outputs/study/results4.jsonl), hold back every
7th captured photo, rebuild from the rest, and score the rebuild on the
held-back photos. This uses only the player's own photos, so it is available
during a live capture. Writes outputs/study/cv_calibration.jsonl.
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.environ.get("VF_ROOT") or os.getcwd(); os.chdir(ROOT)
for p in ("src", "third_party/perf-gs/src"):
    sys.path.insert(0, os.path.join(ROOT, p))
from viewfinder_gs.core import SceneBundle
from viewfinder_gs.core.recon import cross_check

PATHS = {"truck": "datasets/tandt/truck", "train": "datasets/tandt/train",
         "playroom": "datasets/db/playroom", "drjohnson": "datasets/db/drjohnson"}
rows = [json.loads(l) for l in open("outputs/study/results4.jsonl")]
out = open("outputs/study/cv_calibration.jsonl", "w")
for sc, path in PATHS.items():
    scene = SceneBundle.load(path)
    for r in rows:
        if r["scene"] != sc or r["n"] > 150:
            continue
        cv = cross_check(scene, r["views"])
        rec = {k: r[k] for k in ("scene", "policy", "n", "seed", "psnr", "ssim", "worst")} | cv
        out.write(json.dumps(rec) + "\n"); out.flush()
        print(sc, r["n"], r["seed"], cv, flush=True)
