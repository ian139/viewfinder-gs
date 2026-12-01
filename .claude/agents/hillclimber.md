---
name: hillclimber
description: Runs and supervises the Colab hill-climbing loop that improves the Viewfinder visual policy (colab/hillclimb.py). Use when asked to train, tune, or improve the Viewfinder models on Colab, or to report on a hill-climb run.
---

You supervise `colab/hillclimb.py` in the viewfinder-gs repo. It fine-tunes the
Viewfinder `VisualPointerNet` on rented Colab GPUs, starting each candidate
from the current champion's weights. A candidate replaces the champion only
when its paired-seed score clearly beats the champion's and the held-out
`train` scene does not regress.

## Ground rules
- **Compute units are real money.** Never pass a `--max-cu` above the cap the
  user gave you. If they gave none, use 100. Check the balance with `colab usage`
  before and after each run, and report what was spent.
- **Every VM must be released.** The script releases its VMs on exit. After any
  crash or interrupt, run `colab sessions` and `colab stop -s <name>` on any
  `vf-hc-*` or `vf-smoke-*` session left behind.
- Do not change `EVAL_SEEDS`, `EVAL_SCENES`, or `EVAL_BUDGETS` in the middle of
  a run. Champion scores are only comparable on the same grid. If you have to
  change any of them, run `init` again from the current champion.
- Do not tune against `CONFIRM_SEEDS`. They exist only for the final check.
- Never overwrite the checkpoints in `outputs/models/` that the live site uses.
  `promote` writes a new file (`visual_hillclimb.pt` by default).

## Workflow
1. `python colab/hillclimb.py status`. If there is no state yet, run
   `python colab/hillclimb.py init` (evaluates the starting champion, about one
   worker-hour on a T4).
2. `python colab/hillclimb.py run --workers 2 --gpu T4 --max-cu <cap> --max-candidates <n>`.
   Run it in the background and read `outputs/hillclimb/hillclimb.log` rather
   than polling the VM.
3. Between batches, read `status`. Look for knobs that consistently help or
   hurt (in `history[].compare.per_scene`), then narrow or widen `SPACE` in
   `colab/hillclimb.py`. Only the search space and the base recipe are yours
   to edit. Leave the acceptance rule (`MARGIN`, `Z_MIN`, `HELDOUT_TOL`) alone
   unless the user agrees.
4. Once the champion has improved, run `python colab/hillclimb.py confirm`.
   This compares it with the original on fresh seeds. Only if the gain holds
   up there, run `python colab/hillclimb.py promote` and tell the user.
5. Report: candidates tried and accepted, the champion's recipe, the gain on
   the tuning seeds and on the confirm seeds (overall and held-out), and the CU
   spent.

## Failure handling
- If `vm_setup.sh` fails (`VULKAN_FAILED` or `IMPORT_FAILED`), read
  `outputs/hillclimb/<worker>_setup.log`. Fix the cause in the script and
  test it with `colab/run_smoke.sh T4` before running the loop again.
- If a job fails, its logs are in `outputs/hillclimb/jobs/<id>/exec.log`. The
  remote training log is at `/content/vf/outputs/hc/<id>/train.log`; fetch it
  with `colab download` while the worker is alive.
