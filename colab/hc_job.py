"""Hill-climb job runner (runs ON the Colab VM, or locally for testing).

Reads a job spec JSON, optionally trains a candidate (warm-started from the
champion), then evaluates the resulting checkpoint on a fixed paired-seed grid.

Job spec (JSON file given by $HC_JOB, default /content/hc_job.json):
{
  "id": "c0007",
  "arch": "visual",
  "train": true,                       # false = evaluate init_ckpt only
  "init_ckpt": "outputs/hc/champion.pt",
  "train_scenes": ["datasets/tandt/truck", "datasets/db/playroom", ...],
  "train_args": {"finetune_lr": 1.5e-4, "finetune_perfgs_episodes": 24, ...},
  "eval_scenes": ["datasets/tandt/truck", "datasets/tandt/train", ...],
  "eval_seeds": [100, 101, ...],
  "eval_budgets": [15, 30],
  "travel_cost": 0.25
}

Writes outputs/hc/<id>/result.json (+ candidate.pt) and prints HC_RESULT=<json>.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(os.environ.get("VF_ROOT", "/content/vf"))
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
for _p in ("src", "third_party/perf-gs/src"):
    _abs = os.path.join(str(ROOT), _p)
    if _abs not in sys.path:
        sys.path.insert(0, _abs)

job = json.loads(Path(os.environ.get("HC_JOB", "/content/hc_job.json")).read_text())
out_dir = ROOT / "outputs" / "hc" / job["id"]
out_dir.mkdir(parents=True, exist_ok=True)
result: dict = {"id": job["id"], "job": job, "ok": False}
t_start = time.time()


def train() -> Path:
    ckpt = out_dir / "candidate.pt"
    cmd = [
        sys.executable, "examples/train_multi_scene.py",
        "--scenes", *job["train_scenes"],
        "--arch", job.get("arch", "visual"),
        "--save-path", str(ckpt),
    ]
    if job.get("init_ckpt"):
        cmd += ["--init-ckpt", job["init_ckpt"]]
    for key, val in (job.get("train_args") or {}).items():
        flag = "--" + key.replace("_", "-")
        if isinstance(val, bool):
            cmd.append(flag if val else "--no-" + key.replace("_", "-"))
        elif isinstance(val, list):
            cmd += [flag, *map(str, val)]
        else:
            cmd += [flag, str(val)]
    print("[hc_job] train:", " ".join(cmd), flush=True)
    log = (out_dir / "train.log").open("w")
    proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    if proc.returncode != 0 or not ckpt.exists():
        tail = (out_dir / "train.log").read_text()[-2000:]
        raise RuntimeError(f"training failed (rc={proc.returncode}):\n{tail}")
    return ckpt


def evaluate(ckpt: Path) -> list[dict]:
    import numpy as np

    import viewfinder_gs  # noqa: F401
    from viewfinder_gs.core.recon import HD_RECIPE
    from viewfinder_gs.env.baselines import make_policy

    arch = job.get("arch", "visual")
    spec = job.get("policy") or f"{arch}:{ckpt}"
    lam = float(job.get("travel_cost", 0.25))
    # "final" scores the splat the user actually gets (full reconstruction of the
    # captured photos); "preview" scores the quick in-episode model.
    metric = job.get("metric", "final")
    rows: list[dict] = []
    for scene_path in job["eval_scenes"]:
        import gymnasium as gym

        env = gym.make(
            "ViewfinderVisual-v0" if arch == "visual" else "Viewfinder-v0",
            scene_path=scene_path,
            backend="perf-gs",
            budget=max(job["eval_budgets"]),
            steps_per_view=80,
            travel_cost_weight=lam,
            final_recon=dict(HD_RECIPE) if metric == "final" else None,
        )
        base = env.unwrapped
        for budget in job["eval_budgets"]:
            base.budget = int(budget)
            for seed in job["eval_seeds"]:
                policy = make_policy(spec, seed=seed)
                obs, info = env.reset(seed=seed)
                policy.reset(seed=seed)
                done, last = False, info
                while not done:
                    action = int(policy.select_action(obs, base.action_masks()))
                    obs, _r, term, trunc, last = env.step(action)
                    done = term or trunc
                travel = float(last.get("cumulative_travel_norm", 0.0))
                if metric == "final":
                    psnr, ssim = float(last["final_psnr"]), float(last["final_ssim"])
                    worst = float(last["final_worst_psnr"])
                    score = psnr + 0.5 * worst
                else:
                    psnr, ssim, worst = float(last["psnr"]), float(last.get("ssim", np.nan)), float("nan")
                    score = psnr - lam * travel
                rows.append({
                    "scene": Path(scene_path).name, "budget": int(budget), "seed": int(seed),
                    "psnr": round(psnr, 4), "ssim": round(ssim, 4), "worst": round(worst, 3),
                    "travel": round(travel, 4), "score": round(score, 4),
                })
                print("[hc_job] eval", rows[-1], flush=True)
        env.close()
    return rows


try:
    ckpt = Path(job["init_ckpt"])
    if job.get("train", True):
        t0 = time.time()
        ckpt = train()
        result["train_s"] = round(time.time() - t0, 1)
    t0 = time.time()
    result["eval"] = evaluate(ckpt)
    result["eval_s"] = round(time.time() - t0, 1)
    result["ckpt"] = str(ckpt)
    result["ok"] = True
except Exception as exc:
    result["error"] = f"{type(exc).__name__}: {exc}"
    result["traceback"] = traceback.format_exc()[-3000:]
result["total_s"] = round(time.time() - t_start, 1)
(out_dir / "result.json").write_text(json.dumps(result, indent=2))
print("HC_RESULT=" + json.dumps(result), flush=True)
