"""Score view-selection strategies by the quality of the FINAL splat.

For each (scene, strategy, N, seed): let the strategy pick N photos, then run
one proper reconstruction (core/recon.py) on exactly those photos and evaluate
it on held-out views. Prints SEL=<json> rows.

Usage: python colab/select_eval.py '<json config>'
  {"scenes": [...], "policies": ["even", "coverage", ...], "ns": [30, 45],
   "seeds": [0], "recon": {"iters": 7000, "init": "colmap_subset", "grad_thresh": 0.0015}}
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

ROOT = os.environ.get("VF_ROOT") or ("/content/vf" if os.path.isdir("/content/vf") else os.getcwd())
os.chdir(ROOT)
for _p in ("src", "third_party/perf-gs/src"):
    if os.path.join(ROOT, _p) not in sys.path:
        sys.path.insert(0, os.path.join(ROOT, _p))

from viewfinder_gs.core import SceneBundle
from viewfinder_gs.core.recon import reconstruct

GPU_POLICIES = ("uncertainty", "visual:", "attention:")


def pick_views(scene: SceneBundle, policy: str, n: int, seed: int) -> list[int]:
    cand = np.asarray(scene.candidate_indices)
    if policy == "even":
        off = seed % max(1, len(cand) // n)
        idx = (np.linspace(0, len(cand) - 1, n).astype(int) + off) % len(cand)
        return [int(cand[i]) for i in idx]
    if policy.startswith("select:"):  # registered non-RL selectors (colab/selectors.py)
        sys.path.insert(0, os.path.join(ROOT, "colab"))
        import selectors_vf

        return selectors_vf.SELECTORS[policy[len("select:"):]](scene, n, seed)

    from viewfinder_gs.env import ViewfinderEnv
    from viewfinder_gs.env.baselines import make_policy

    backend = "perf-gs" if policy.startswith(GPU_POLICIES) else "mock"
    kw = dict(budget=n - 1, backend=backend, steps_per_view=80)
    if policy.startswith("visual:"):
        kw.update(include_visual_probes=True, include_recon_features=True,
                  trainer_kwargs={"init_mode": "random_cloud", "sh_degree": 1})
    env = ViewfinderEnv(scene=scene, **kw)
    pol = make_policy(policy, seed=seed)
    obs, _ = env.reset(seed=seed)
    pol.reset(seed=seed)
    done = False
    while not done:
        obs, _r, term, trunc, _ = env.step(int(pol.select_action(obs, env.action_masks())))
        done = term or trunc
    views = list(env.trainer.active_views)
    env.close()
    return views


def main() -> None:
    cfg = json.loads(os.environ.get("VF_CFG") or (sys.argv[1] if len(sys.argv) > 1 and sys.argv[1].startswith("{") else "{}"))
    recon = {"iters": 7000, "init": "colmap_subset", "grad_thresh": 0.0015} | cfg.get("recon", {})
    for scene_path in cfg.get("scenes", ["datasets/tandt/truck"]):
        scene = SceneBundle.load(scene_path)
        for policy in cfg.get("policies", ["even", "coverage"]):
            for n in cfg.get("ns", [30]):
                for seed in cfg.get("seeds", [0]):
                    views = pick_views(scene, policy, n, seed)
                    r = reconstruct(scene, views, seed=seed, **recon)
                    print("SEL=" + json.dumps({
                        "scene": scene.name, "policy": policy.split("/")[-1], "n": len(views),
                        "seed": seed, "psnr": round(r.psnr, 3), "ssim": round(r.ssim, 4), "worst": round(r.worst_psnr, 2),
                        "init_pts": r.n_init_points, "s": round(r.seconds, 1), "views": views,
                    }), flush=True)


if __name__ == "__main__":
    main()
