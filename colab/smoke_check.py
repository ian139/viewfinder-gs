"""Colab smoke test (runs ON the VM via `colab exec`).

Answers three questions with real numbers:
  1. Does perf-gs open a Vulkan device on this GPU?
  2. How long does one real episode take (15 and 30 photos)?
  3. Do the shipped checkpoints load and play?

Prints one JSON line prefixed with SMOKE_RESULT= and writes
/content/vf/outputs/smoke_result.json.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
import traceback
from shutil import which as shutil_which

ROOT = os.environ.get("VF_ROOT", "/content/vf")
os.chdir(ROOT)
sys.path.insert(0, ROOT)
for _p in ("src", "third_party/perf-gs/src"):
    _abs = os.path.join(str(ROOT), _p)
    if _abs not in sys.path:
        sys.path.insert(0, _abs)

result: dict = {"python": platform.python_version()}


def gpu_name() -> str:
    if not shutil_which("nvidia-smi"):
        return platform.machine()
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
        capture_output=True, text=True,
    )
    return out.stdout.strip()


def run_episode(policy_spec: str, budget: int, seed: int = 0) -> dict:
    import gymnasium as gym

    import viewfinder_gs  # noqa: F401  (registers envs)
    from viewfinder_gs.env.baselines import make_policy

    env_id = "ViewfinderVisual-v0" if policy_spec.startswith("visual:") else "Viewfinder-v0"
    t0 = time.time()
    env = gym.make(
        env_id,
        scene_path="datasets/tandt/truck",
        backend="perf-gs",
        budget=budget,
        steps_per_view=80,
        travel_cost_weight=0.25,
    )
    policy = make_policy(policy_spec, seed=seed)
    obs, info = env.reset(seed=seed)
    policy.reset(seed=seed)
    t_reset = time.time() - t0
    done, steps, last = False, 0, info
    t1 = time.time()
    while not done:
        mask = env.unwrapped.action_masks()
        action = int(policy.select_action(obs, mask))
        obs, _r, term, trunc, last = env.step(action)
        done = term or trunc
        steps += 1
    t_steps = time.time() - t1
    env.close()
    return {
        "policy": policy_spec,
        "budget": budget,
        "steps": steps,
        "reset_s": round(t_reset, 1),
        "episode_s": round(t_steps, 1),
        "s_per_photo": round(t_steps / max(steps, 1), 2),
        "final_psnr": round(float(last["psnr"]), 3),
    }


try:
    result["gpu"] = gpu_name()
    from trainer.backend.compute.device import create_device  # perf-gs

    t0 = time.time()
    dev = create_device(backend="vulkan")
    info = getattr(dev, "info", None)
    result["vulkan_device"] = str(getattr(info, "adapter_name", info))[:200]
    result["device_init_s"] = round(time.time() - t0, 1)
    del dev

    episodes = []
    for spec, budget in [("coverage", 15), ("coverage", 30)]:
        episodes.append(run_episode(spec, budget))
        print("episode:", episodes[-1], flush=True)
    ckpt = "outputs/models/visual_ppo_multiscene.pt"
    if os.path.exists(ckpt):
        episodes.append(run_episode(f"visual:{ckpt}", 15))
        print("episode:", episodes[-1], flush=True)
    result["episodes"] = episodes
    result["ok"] = True
except Exception as exc:  # report, don't hide
    result["ok"] = False
    result["error"] = f"{type(exc).__name__}: {exc}"
    result["traceback"] = traceback.format_exc()[-3000:]

os.makedirs("outputs", exist_ok=True)
with open("outputs/smoke_result.json", "w") as f:
    json.dump(result, f, indent=2)
print("SMOKE_RESULT=" + json.dumps(result), flush=True)
