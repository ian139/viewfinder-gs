#!/usr/bin/env python3
"""Fan a list of experiment configs out over persistent Colab GPU workers (runs LOCALLY).

Each task is {"script": "colab/select_eval.py", "cfg": {...}}. The script runs in
the worker's kernel with VF_CFG=<cfg json>; every stdout line that starts with a
tag (SEL=, SWEEP=, ...) is appended as JSON to the output .jsonl file.

  python colab/batch.py tasks.json results.jsonl --workers 4 --gpu T4

VMs are released when the queue drains, on error, and on Ctrl-C.
"""
from __future__ import annotations

import argparse
import json
import queue
import re
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hillclimb import Worker, cu_balance, log


def run_detached(w: Worker, i: int, t: dict) -> str:
    return w.run_detached(t["script"], {"VF_CFG": json.dumps(t["cfg"])}, f"/content/task_{i}.log")


TAG = re.compile(r"^([A-Z]+)=(\{.*\})\s*$", re.MULTILINE)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tasks")
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=2, help="Colab allows 2 concurrent GPU sessions")
    ap.add_argument("--gpu", default="T4")
    ap.add_argument("--prefix", default="vf-batch")
    ap.add_argument("--only", default="", help="comma-separated task indices to run")
    a = ap.parse_args()
    tasks = json.loads(Path(a.tasks).read_text())
    q: queue.Queue = queue.Queue()
    only = {int(x) for x in a.only.split(",")} if a.only else None
    for i, t in enumerate(tasks):
        if only is None or i in only:
            q.put((i, t))
    out_lock = threading.Lock()
    start = cu_balance()
    log(f"batch: {q.qsize()} tasks on {a.workers}x{a.gpu}, balance={start}")

    tries: dict[int, int] = {}

    def run(w: Worker) -> None:
        try:
            while True:
                try:
                    i, t = q.get_nowait()
                except queue.Empty:
                    return
                try:
                    if not w.ready:
                        try:
                            w.setup()
                        except Exception as exc:
                            q.put((i, t))  # not this task's fault: hand it back
                            log(f"{w.name}: setup/allocation failed, worker exits: {str(exc)[:300]}")
                            return
                    t0 = time.time()
                    out = run_detached(w, i, t)
                    rows = [dict(json.loads(m.group(2)), _tag=m.group(1), _task=i)
                            for m in TAG.finditer(out)]
                    if not rows:
                        raise RuntimeError("no result rows; tail: " + out[-800:])
                    with out_lock, open(a.out, "a") as f:
                        f.writelines(json.dumps(r) + "\n" for r in rows)
                    log(f"{w.name}: task {i} done ({len(rows)} rows, {time.time() - t0:.0f}s)")
                except Exception as exc:
                    tries[i] = tries.get(i, 0) + 1
                    log(f"{w.name}: task {i} failed (try {tries[i]}): {str(exc)[-600:]}")
                    w.stop()
                    if tries[i] < 3:
                        q.put((i, t))
                    else:
                        log(f"task {i} DROPPED after 3 tries")
        finally:
            w.stop()

    workers = [Worker(f"{a.prefix}-{i}", a.gpu) for i in range(a.workers)]
    threads = [threading.Thread(target=run, args=(w,), daemon=True) for w in workers]
    for t in threads:
        t.start()
    try:
        for t in threads:
            t.join()
    except KeyboardInterrupt:
        for w in workers:
            w.stop()
    end = cu_balance()
    if start is not None and end is not None:
        log(f"batch done: spent {start - end:.2f} CU (balance {end})")


if __name__ == "__main__":
    main()
