#!/usr/bin/env python3
"""Hill-climb the Viewfinder policy on Colab GPUs (runs LOCALLY).

Loop:
  1. Keep one "champion" checkpoint and its paired-seed eval on a fixed grid.
  2. Propose a candidate = champion weights + one or two mutated training knobs.
  3. A Colab worker fine-tunes the candidate and evaluates it on the SAME grid.
  4. Accept only if the paired improvement clears a noise margin AND the
     held-out scene (never trained on) does not get worse.

Workers are persistent Colab GPU sessions (setup once, many candidates).
State lives in outputs/hillclimb/state.json so the loop can be stopped and
resumed at any time. Every Colab VM is released on exit.

Usage:
  python colab/hillclimb.py init                    # eval the starting champion
  python colab/hillclimb.py run --workers 2 --max-cu 300
  python colab/hillclimb.py status
  python colab/hillclimb.py promote                 # copy champion into outputs/models
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
HC = REPO / "outputs" / "hillclimb"
STATE = HC / "state.json"
LOCK = threading.Lock()

# ----------------------------------------------------------------- config ---
TRAIN_SCENES = ["datasets/tandt/truck", "datasets/db/playroom", "datasets/db/drjohnson"]
HELDOUT_SCENE = "train"  # datasets/tandt/train is never trained on
EVAL_SCENES = TRAIN_SCENES + ["datasets/tandt/train"]
EVAL_SEEDS = [100, 101, 102]          # tuning seeds (paired across candidates)
CONFIRM_SEEDS = [200, 201, 202, 203]   # untouched seeds, used only by `confirm`
EVAL_BUDGETS = [30]
TRAVEL_COST = 0.25

# Search space for the Stage-2 perf-gs fine-tune (arch dims stay fixed so the
# champion's weights can always be warm-started).
SPACE: dict[str, list] = {
    "finetune_lr": [5e-5, 1e-4, 1.5e-4, 3e-4],
    "finetune_perfgs_episodes": [12, 24],
    "finetune_epochs": [2, 4, 6],
    "ent_coef": [0.0005, 0.002, 0.005, 0.01],
    "update_every_episodes": [3, 6],
    "budget_choices": [[30], [20, 30], [20, 30, 45]],
    "final_recon_iters": [2000, 3000],
    "final_reward_weight": [0.5, 1.0, 2.0],
    "preview_reward_weight": [0.0, 0.1, 0.3],
}
# Stage-2 fine-tune whose reward is the FINAL splat built from the captured photos
# (core/recon.py), not the quick in-episode preview the original checkpoints chased.
BASE_ARGS = {
    "bc_episodes": 0,
    "finetune_lr": 1.5e-4,
    "finetune_perfgs_episodes": 12,
    "finetune_epochs": 4,
    "ent_coef": 0.002,
    "travel_cost": 0.0,
    "update_every_episodes": 3,
    "budget_choices": [20, 30],
    "final_recon_iters": 3000,
    "final_reward_weight": 1.0,
    "preview_reward_weight": 0.1,
}

# Acceptance: mean paired score gain must exceed MARGIN and Z_MIN standard
# errors; held-out scene may not drop by more than HELDOUT_TOL.
MARGIN = 0.1
Z_MIN = 1.5
HELDOUT_TOL = 0.05


# ------------------------------------------------------------------ utils ---
def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    HC.mkdir(parents=True, exist_ok=True)
    with (HC / "hillclimb.log").open("a") as f:
        f.write(line + "\n")


def load_state() -> dict:
    return json.loads(STATE.read_text())


def save_state(state: dict) -> None:
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2))
    tmp.replace(STATE)


def colab(*args: str, timeout_s: float | None = None, check: bool = True, stdin: str | None = None) -> str:
    proc = subprocess.run(
        ["colab", *args], input=stdin, capture_output=True, text=True, timeout=timeout_s,
    )
    out = proc.stdout + proc.stderr
    if check and proc.returncode != 0:
        raise RuntimeError(f"colab {' '.join(args[:3])} failed rc={proc.returncode}: {out[-1500:]}")
    return out


def cu_balance() -> float | None:
    try:
        m = re.search(r"balance:\s*([\d.]+)", colab("usage", check=False, timeout_s=120))
        return float(m.group(1)) if m else None
    except Exception:
        return None


def key(row: dict) -> tuple:
    return (row["scene"], row["budget"], row["seed"])


def compare(champ: list[dict], cand: list[dict]) -> dict:
    """Paired per-(scene, budget, seed) score differences."""
    c = {key(r): r for r in champ}
    diffs, held = [], []
    per_scene: dict[str, list[float]] = {}
    for r in cand:
        if key(r) not in c:
            continue
        d = r["score"] - c[key(r)]["score"]
        diffs.append(d)
        per_scene.setdefault(r["scene"], []).append(d)
        if r["scene"] == HELDOUT_SCENE:
            held.append(d)
    n = len(diffs)
    mean = sum(diffs) / n if n else float("nan")
    sd = math.sqrt(sum((d - mean) ** 2 for d in diffs) / (n - 1)) if n > 1 else float("inf")
    se = sd / math.sqrt(n) if n > 1 else float("inf")
    held_mean = sum(held) / len(held) if held else 0.0
    z = mean / se if se > 0 else 0.0
    accept = n > 0 and mean > MARGIN and z >= Z_MIN and held_mean > -HELDOUT_TOL
    return {
        "n": n, "mean_gain": round(mean, 4), "se": round(se, 4), "z": round(z, 2),
        "heldout_gain": round(held_mean, 4),
        "per_scene": {s: round(sum(v) / len(v), 4) for s, v in per_scene.items()},
        "accept": bool(accept),
    }


def summarize(rows: list[dict]) -> dict:
    out: dict = {}
    for r in rows:
        k = f"{r['scene']}@{r['budget']}"
        out.setdefault(k, []).append(r)
    return {
        k: {
            "psnr": round(sum(x["psnr"] for x in v) / len(v), 3),
            "score": round(sum(x["score"] for x in v) / len(v), 3),
        }
        for k, v in sorted(out.items())
    }


# ---------------------------------------------------------------- worker ---
LAUNCH = """
import os, shlex, subprocess
script, log = os.environ["VF_SCRIPT"], os.environ["VF_LOG"]
env = dict(os.environ, VF_ROOT="/content/vf", PYTHONUNBUFFERED="1")
cmd = f"cd /content/vf && python {shlex.quote(script)} > {log} 2>&1; echo __EXIT__=$? >> {log}"
subprocess.Popen(["bash", "-c", cmd], env=env, start_new_session=True)
print("launched", log)
"""
POLL = """
import os
log = os.environ["VF_LOG"]
txt = open(log).read() if os.path.exists(log) else ""
print("__DONE__" if "__EXIT__=" in txt else "__RUNNING__", len(txt))
"""


class Worker:
    def __init__(self, name: str, gpu: str):
        self.name, self.gpu = name, gpu
        self.ready = False

    def setup(self) -> None:
        log(f"{self.name}: allocating {self.gpu}")
        colab("new", "-s", self.name, "--gpu", self.gpu, timeout_s=900)
        bundle = HC / f"{self.name}_bundle.tgz"
        subprocess.run([str(REPO / "colab" / "bundle.sh"), str(bundle)], check=True, capture_output=True)
        colab("upload", "-s", self.name, str(bundle), "/content/vf_bundle.tgz", timeout_s=900)
        colab("upload", "-s", self.name, str(REPO / "colab" / "vm_setup.sh"), "/content/vm_setup.sh", timeout_s=300)
        out = colab(
            "exec", "--timeout", "1800", "-s", self.name,
            stdin="%%bash\nSCENE_SETS='tandt db' bash /content/vm_setup.sh\n", timeout_s=3600, check=False,
        )
        (HC / f"{self.name}_setup.log").write_text(out)
        if "SETUP_DONE" not in out:
            raise RuntimeError(f"{self.name}: VM setup failed (see {self.name}_setup.log)")
        self.ready = True
        log(f"{self.name}: ready")

    def run_job(self, job: dict, champion_ckpt: Path) -> dict:
        if not self.ready:
            self.setup()
        jdir = HC / "jobs" / job["id"]
        jdir.mkdir(parents=True, exist_ok=True)
        (jdir / "job.json").write_text(json.dumps(job, indent=2))
        colab("upload", "-s", self.name, str(champion_ckpt), "/content/vf/" + job["init_ckpt"], timeout_s=600)
        colab("upload", "-s", self.name, str(jdir / "job.json"), "/content/hc_job.json", timeout_s=300)
        out = self.run_detached("colab/hc_job.py", {}, f"/content/hc_{job['id']}.log")
        (jdir / "exec.log").write_text(out)
        m = re.search(r"^HC_RESULT=(.*)$", out, re.MULTILINE)
        if not m:
            raise RuntimeError(f"{self.name}: no HC_RESULT for {job['id']} (see {jdir / 'exec.log'})")
        result = json.loads(m.group(1))
        if result.get("ok") and job.get("train", True):
            colab("download", "-s", self.name, f"/content/vf/outputs/hc/{job['id']}/candidate.pt",
                  str(jdir / "candidate.pt"), timeout_s=600)
        (jdir / "result.json").write_text(json.dumps(result, indent=2))
        return result

    def run_detached(self, script: str, env: dict[str, str], log_path: str) -> str:
        """Run ``script`` as a detached process on the VM, poll its log until it exits, and
        return the log. Survives drops of the `colab exec` output stream on long jobs."""
        if not self.ready:
            self.setup()
        env_args: list[str] = []
        for k, v in {**env, "VF_SCRIPT": script, "VF_LOG": log_path}.items():
            env_args += ["--env", f"{k}={v}"]
        colab("exec", "--timeout", "120", "-s", self.name, *env_args, stdin=LAUNCH, timeout_s=600)
        misses = 0
        while True:
            time.sleep(60)
            try:
                out = colab("exec", "--timeout", "120", "-s", self.name, "--env", "VF_LOG=" + log_path,
                            stdin=POLL, timeout_s=600, check=False)
            except Exception as exc:  # transient CLI hiccup: keep polling
                log(f"{self.name}: poll error {str(exc)[:200]}")
                continue
            if "__DONE__" in out:
                break
            if "__RUNNING__" not in out:
                misses += 1
                if misses >= 5:
                    raise RuntimeError(f"{self.name}: VM unreachable while job ran: {out[-300:]}")
            else:
                misses = 0
        local = HC / "logs" / f"{self.name}{log_path.replace('/', '_')}"
        local.parent.mkdir(parents=True, exist_ok=True)
        colab("download", "-s", self.name, log_path, str(local), timeout_s=600)
        return local.read_text()

    def stop(self) -> None:
        colab("stop", "-s", self.name, check=False, timeout_s=300)
        self.ready = False


# -------------------------------------------------------------- proposals ---
def propose(state: dict, rng: random.Random) -> dict:
    """Mutate 1–2 knobs of the champion's training recipe (avoid exact repeats)."""
    base = state["champion"]["train_args"]
    tried = {
        json.dumps({k: v for k, v in h["job"]["train_args"].items() if k != "seed"}, sort_keys=True)
        for h in state["history"]
    }
    for _ in range(200):
        args = copy.deepcopy(base)
        for k in rng.sample(sorted(SPACE), k=rng.choice([1, 1, 2])):
            choices = [v for v in SPACE[k] if v != args.get(k)]
            args[k] = rng.choice(choices)
        if json.dumps(args, sort_keys=True) not in tried:
            break
    state["next_id"] += 1
    return {
        "id": f"c{state['next_id']:04d}",
        "arch": "visual",
        "train": True,
        "init_ckpt": "outputs/hc/champion.pt",
        "train_scenes": TRAIN_SCENES,
        "train_args": args | {"seed": rng.randrange(1_000_000)},
        "eval_scenes": EVAL_SCENES,
        "eval_seeds": EVAL_SEEDS,
        "eval_budgets": EVAL_BUDGETS,
        "travel_cost": TRAVEL_COST,
        "metric": "final",
    }


# --------------------------------------------------------------- commands ---
def cmd_init(a: argparse.Namespace) -> None:
    HC.mkdir(parents=True, exist_ok=True)
    src = Path(a.ckpt)
    shutil.copy(src, HC / "champion.pt")
    shutil.copy(src, HC / "original.pt")
    state = {
        "created": time.strftime("%Y-%m-%d %H:%M"),
        "next_id": 0,
        "champion": {"id": "c0000", "source": str(src), "train_args": BASE_ARGS, "eval": None},
        "champion_original": str(HC / "original.pt"),
        "history": [],
        "cu_start": cu_balance(),
    }
    save_state(state)
    w = Worker(f"vf-hc-{a.gpu.lower()}-0", a.gpu)
    try:
        job = {
            "id": "c0000", "arch": "visual", "train": False, "init_ckpt": "outputs/hc/champion.pt",
            "eval_scenes": EVAL_SCENES, "eval_seeds": EVAL_SEEDS, "eval_budgets": EVAL_BUDGETS,
            "travel_cost": TRAVEL_COST,
        }
        job["metric"] = "final"
        res = w.run_job(job, HC / "champion.pt")
        if not res.get("ok"):
            raise RuntimeError(res.get("error"))
        state["champion"]["eval"] = res["eval"]
        save_state(state)
        log(f"champion evaluated: {json.dumps(summarize(res['eval']))}")
        # Reference to beat: the non-learned pose-coverage planner on the same grid.
        ref = dict(job, id="ref_fps", policy="fps")
        rres = w.run_job(ref, HC / "champion.pt")
        if rres.get("ok"):
            state["reference"] = {"policy": "fps", "eval": rres["eval"],
                                  "vs_champion": compare(res["eval"], rres["eval"])}
            save_state(state)
            log(f"fps reference: {json.dumps(summarize(rres['eval']))}")
    finally:
        if not a.keep:
            w.stop()


def cmd_run(a: argparse.Namespace) -> None:
    state = load_state()
    if not state["champion"]["eval"]:
        sys.exit("Run `init` first (champion has no eval).")
    rng = random.Random(a.seed)
    start_cu = cu_balance()
    log(f"run: workers={a.workers} gpu={a.gpu} max_cu={a.max_cu} max_candidates={a.max_candidates} "
        f"balance={start_cu}")
    stop = threading.Event()
    counter = {"n": 0}

    def budget_ok() -> bool:
        if counter["n"] >= a.max_candidates:
            return False
        bal = cu_balance()
        if bal is not None and start_cu is not None and start_cu - bal >= a.max_cu:
            log(f"CU cap reached ({start_cu - bal:.1f} >= {a.max_cu})")
            return False
        return True

    def loop(w: Worker) -> None:
        try:
            while not stop.is_set():
                with LOCK:
                    if not budget_ok():
                        stop.set()
                        break
                    counter["n"] += 1
                    st = load_state()
                    job = propose(st, rng)
                    save_state(st)
                    champ_snapshot = HC / f"champion_for_{job['id']}.pt"
                    shutil.copy(HC / "champion.pt", champ_snapshot)
                    champ_id = st["champion"]["id"]
                log(f"{w.name}: {job['id']} <- {champ_id} with {job['train_args']}")
                try:
                    res = w.run_job(job, champ_snapshot)
                except Exception as exc:  # VM died or similar: rebuild once
                    log(f"{w.name}: {job['id']} error: {exc}; rebuilding worker")
                    w.stop()
                    try:
                        res = w.run_job(job, champ_snapshot)
                    except Exception as exc2:
                        res = {"ok": False, "error": str(exc2)}
                finally:
                    champ_snapshot.unlink(missing_ok=True)
                with LOCK:
                    st = load_state()
                    entry = {"job": job, "worker": w.name, "parent": champ_id,
                             "ok": bool(res.get("ok")), "error": res.get("error"),
                             "train_s": res.get("train_s"), "eval_s": res.get("eval_s")}
                    if res.get("ok"):
                        # Compare against the CURRENT champion on the same grid.
                        cmp_ = compare(st["champion"]["eval"], res["eval"])
                        entry["compare"] = cmp_
                        entry["summary"] = summarize(res["eval"])
                        verdict = "ACCEPT" if cmp_["accept"] else "reject"
                        log(f"{job['id']}: {verdict} gain={cmp_['mean_gain']:+.3f} z={cmp_['z']} "
                            f"heldout={cmp_['heldout_gain']:+.3f} per_scene={cmp_['per_scene']}")
                        if cmp_["accept"]:
                            cand = HC / "jobs" / job["id"] / "candidate.pt"
                            shutil.copy(cand, HC / "champion.pt")
                            shutil.copy(cand, HC / f"champion_{job['id']}.pt")
                            st["champion"] = {"id": job["id"], "source": str(cand),
                                              "train_args": {k: v for k, v in job["train_args"].items() if k != "seed"},
                                              "eval": res["eval"], "parent": champ_id}
                    else:
                        log(f"{job['id']}: FAILED {res.get('error', '')[:300]}")
                    st["history"].append(entry)
                    save_state(st)
        finally:
            w.stop()
            log(f"{w.name}: released")

    workers = [Worker(f"vf-hc-{a.gpu.lower()}-{i}", a.gpu) for i in range(a.workers)]
    threads = [threading.Thread(target=loop, args=(w,), daemon=True) for w in workers]
    for t in threads:
        t.start()
    try:
        for t in threads:
            t.join()
    except KeyboardInterrupt:
        log("interrupted: releasing workers")
        stop.set()
        for w in workers:
            w.stop()
    end_cu = cu_balance()
    if start_cu is not None and end_cu is not None:
        log(f"run finished: spent {start_cu - end_cu:.1f} CU, balance {end_cu}")


def cmd_status(_a: argparse.Namespace) -> None:
    st = load_state()
    ch = st["champion"]
    print(f"champion: {ch['id']} (parent {ch.get('parent')}) args={ch['train_args']}")
    if ch["eval"]:
        for k, v in summarize(ch["eval"]).items():
            print(f"  {k:22s} psnr={v['psnr']:.3f} score={v['score']:.3f}")
    acc = [h for h in st["history"] if h.get("compare", {}).get("accept")]
    print(f"candidates: {len(st['history'])} tried, {len(acc)} accepted, "
          f"{sum(not h['ok'] for h in st['history'])} failed")
    for h in st["history"][-10:]:
        c = h.get("compare") or {}
        print(f"  {h['job']['id']} {'ACC' if c.get('accept') else '   '} gain={c.get('mean_gain')} "
              f"z={c.get('z')} heldout={c.get('heldout_gain')} {h['job']['train_args']}")
    if st.get("reference"):
        print(f"fps reference vs starting champion: {st['reference']['vs_champion']}")
        if ch["eval"]:
            print(f"current champion vs fps: {compare(st['reference']['eval'], ch['eval'])}")
    print(f"CU balance now: {cu_balance()} (at init: {st.get('cu_start')})")


def cmd_confirm(a: argparse.Namespace) -> None:
    """Re-test champion vs. the original checkpoint on seeds never used for tuning."""
    st = load_state()
    w = Worker(f"vf-hc-{a.gpu.lower()}-confirm", a.gpu)
    try:
        evals = {}
        for tag, ckpt in [("original", Path(st["champion_original"])), ("champion", HC / "champion.pt"),
                          ("fps", HC / "champion.pt")]:
            job = {"id": f"confirm_{tag}_{st['champion']['id']}", "arch": "visual", "train": False,
                   "init_ckpt": "outputs/hc/champion.pt", "eval_scenes": EVAL_SCENES,
                   "eval_seeds": CONFIRM_SEEDS, "eval_budgets": EVAL_BUDGETS, "travel_cost": TRAVEL_COST,
                   "metric": "final"}
            if tag == "fps":
                job["policy"] = "fps"
            res = w.run_job(job, ckpt)
            if not res.get("ok"):
                raise RuntimeError(res.get("error"))
            evals[tag] = res["eval"]
        cmp_ = compare(evals["original"], evals["champion"])
        vs_fps = compare(evals["fps"], evals["champion"])
        st["confirm"] = {"champion": st["champion"]["id"], "compare": cmp_, "vs_fps": vs_fps,
                         "fps": summarize(evals["fps"]),
                         "original": summarize(evals["original"]), "candidate": summarize(evals["champion"])}
        save_state(st)
        log(f"confirm {st['champion']['id']} vs original on fresh seeds: {cmp_}")
        log(f"confirm {st['champion']['id']} vs fps planner on fresh seeds: {vs_fps}")
    finally:
        w.stop()


def cmd_promote(a: argparse.Namespace) -> None:
    st = load_state()
    dest = REPO / "outputs" / "models" / a.name
    shutil.copy(HC / "champion.pt", dest)
    print(f"copied champion {st['champion']['id']} -> {dest}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    pi = sub.add_parser("init")
    pi.add_argument("--ckpt", default="outputs/models/visual_ppo_multiscene.pt")
    pi.add_argument("--gpu", default="T4")
    pi.add_argument("--keep", action="store_true")
    pr = sub.add_parser("run")
    pr.add_argument("--workers", type=int, default=2)
    pr.add_argument("--gpu", default="T4")
    pr.add_argument("--max-cu", type=float, default=200.0)
    pr.add_argument("--max-candidates", type=int, default=20)
    pr.add_argument("--seed", type=int, default=0)
    sub.add_parser("status")
    pc = sub.add_parser("confirm")
    pc.add_argument("--gpu", default="T4")
    pp = sub.add_parser("promote")
    pp.add_argument("--name", default="visual_hillclimb.pt")
    a = p.parse_args()
    {"init": cmd_init, "run": cmd_run, "status": cmd_status, "confirm": cmd_confirm,
     "promote": cmd_promote}[a.cmd](a)


if __name__ == "__main__":
    main()
