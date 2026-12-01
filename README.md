# viewfinder-gs

A CUDA-free Gymnasium RL sandbox, fixed-budget Arena, and live capture coach for active 3D Gaussian Splatting, powered by [`perf-gs`](https://github.com/electronicarts/perf-gs).

An agent starts with a blank zero-prior 3DGS scene and a tight photo budget (e.g. 15 shots). Each step it picks where to move the camera next, runs real incremental `perf-gs` training on the views captured so far, and gets scored on held-out views (`PSNR`, `SSIM`, and camera travel distance). Runs natively on Apple Silicon (MoltenVK) and Windows/AMD/NVIDIA via Vulkan.

![Viewfinder live 3DGS UI](docs/assets/viewfinder_ui.png)

## Setup

Install `perf-gs` and `viewfinder-gs`, then grab the starter scenes:

```bash
./scripts/setup.sh
.venv/bin/python third_party/perf-gs/scripts/data/download_tandt_db.py --set tandt --dest datasets
```

On macOS Apple Silicon, install Vulkan/MoltenVK first (`brew install molten-vk vulkan-loader`). To also pull the Deep Blending indoor rooms (`playroom`, `drjohnson`), pass `--set db`.

Pre-trained multi-scene checkpoints (`visual_ppo_multiscene.pt`, `attention_ppo_multiscene.pt`, `visual_ppo_travel.pt`) are attached to the [v0.1.0 release](https://github.com/ian139/viewfinder-gs/releases/tag/v0.1.0). Drop them into `outputs/models/` to try them right away.

## Usage

### 1. Live Capture UI (`viewfinder-ui`)

Opens a local browser UI with a 3D orbit view, live held-out and next-view 3DGS renders, policy switching, and optional phone camera mode:

```bash
# Quick CPU demo (no dataset needed)
.venv/bin/viewfinder-ui

# Real GPU 3DGS on a COLMAP scene with auto-discovered models
.venv/bin/viewfinder-ui --scene datasets/tandt/truck --backend perf-gs --models-dir outputs/models

# Let players switch between several scenes (start screen and research toolbar)
.venv/bin/viewfinder-ui --scene datasets/tandt/truck \
  --scenes datasets/tandt/train datasets/db/playroom datasets/db/drjohnson \
  --backend perf-gs --models-dir outputs/models
```

In game mode you can play 15, 30, 45 or 60 photos against AI opponents. After a round, **Build final HD splats** runs a proper reconstruction on each side's photos (see [How many photos make a usable splat?](#how-many-photos-make-a-usable-splat)) and labels each result usable or not. During a round, **Can I stop now?** runs a leave-some-out self-check on your own photos and tells you when more photos have stopped helping.

### 2. Benchmark Arena (`viewfinder-arena`)

Evaluates heuristic baselines and trained checkpoints on identical seeds and photo budgets, saving replayable JSON tapes, milestone render strips, and a Markdown leaderboard:

```bash
.venv/bin/viewfinder-arena \
  --scene datasets/tandt/truck \
  --policies random farthest coverage uncertainty \
  --models-dir outputs/models \
  --budget 15 --seeds 0 1 2 --backend perf-gs
```

### 3. Gymnasium RL Environment (`gym.make`)

Importing `viewfinder_gs` registers two environments:

- **`Viewfinder-v0`**: 10-dim geometric camera features (`Discrete(N)` + `action_masks()`).
- **`ViewfinderVisual-v0`**: 14-dim geometry + 3DGS visibility features plus live candidate render probes (`36×64` RGB thumbnails + blur/hole stats, zero target leakage).

```python
import gymnasium as gym
import viewfinder_gs  # registers Viewfinder-v0 and ViewfinderVisual-v0

env = gym.make(
    "ViewfinderVisual-v0",
    scene_path="datasets/tandt/truck",
    backend="perf-gs",          # or "mock" for sub-ms CPU prototyping
    budget=15,
    steps_per_view=80,
    travel_cost_weight=0.25,    # reward = delta_psnr - lambda * step_travel_norm
)
obs, info = env.reset(seed=0)
done = False
while not done:
    mask = env.unwrapped.action_masks()
    action = int(mask.nonzero()[0][0])
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
env.close()
```

## Training & Model Zoo

Both learned architectures (`AttentionPointerNet` and render-conditioned `VisualPointerNet`) are permutation-equivariant Set-Transformer pointer networks, so a single checkpoint transfers zero-shot across scenes with different camera counts (`N`) and into the live phone ring.

Any `.pt` or `.zip` dropped into `--models-dir` (default `outputs/models/`) shows up automatically in `viewfinder-ui` and `viewfinder-arena`.

Train a multi-scene `VisualPointerNet` on outdoor + indoor scenes:

```bash
.venv/bin/python examples/train_multi_scene.py \
  --scenes datasets/tandt/truck datasets/db/playroom datasets/db/drjohnson \
  --arch visual --travel-cost 0.0 \
  --bc-episodes 12 --ppo-episodes 15 \
  --out outputs/models/visual_ppo_multiscene.pt
```

Reproduce the 3-scene paired-seed benchmark:

```bash
.venv/bin/python examples/run_multiscene_eval.py \
  --eval-scenes datasets/tandt/train datasets/db/playroom datasets/tandt/truck \
  --attention-ckpt outputs/models/attention_ppo_multiscene.pt \
  --visual-ckpt outputs/models/visual_ppo_multiscene.pt \
  --visual-travel-ckpt outputs/models/visual_ppo_travel.pt \
  --out-dir outputs/multiscene \
  --seeds 0 1 2 --budget 15 --steps-per-view 80 \
  --init-mode random_cloud --sh-degree 1 --travel-cost 0.25 --visual-probe-k 12
```

## Multi-Scene Results (Zero-Prior `random_cloud`, Real GPU `perf-gs`)

Models were trained on `{truck, playroom, drjohnson}` and tested across 3 paired seeds (`0, 1, 2`, 15 shots, 80 SlangPy steps/view, `downsample=4`, `sh_degree=1`) on Apple Silicon MoltenVK. **`train` was never seen during training.** `Score = Final PSNR - 0.25 · Travel_norm`.

| Policy | Unseen `train` PSNR (dB) | Unseen `train` Score (`λ=0.25`) | Indoor `playroom` PSNR (dB) | Indoor `playroom` Score (`λ=0.25`) | Outdoor `truck` PSNR (dB) | Outdoor `truck` Score (`λ=0.25`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `coverage` | **12.23 ± 0.15** | 9.14 ± 0.13 | 14.33 ± 0.71 | 11.51 ± 0.65 | **14.49 ± 0.27** | 10.84 ± 0.28 |
| `farthest` | **12.23 ± 0.20** | 8.98 ± 0.34 | 14.29 ± 0.55 | 11.10 ± 0.45 | 14.43 ± 0.10 | 10.41 ± 0.18 |
| `visual_ppo_multiscene` | 12.16 ± 0.19 | 9.24 ± 0.18 | 14.76 ± 0.27 | 12.09 ± 0.11 | 14.47 ± 0.13 | 11.01 ± 0.23 |
| `attention_ppo_multiscene` | 11.87 ± 0.30 | 9.42 ± 0.43 | **14.97 ± 0.39** | 12.03 ± 0.51 | 13.89 ± 0.11 | 10.68 ± 0.08 |
| `uncertainty` | 11.70 ± 0.16 | 8.77 ± 0.51 | 14.89 ± 0.33 | 12.10 ± 0.05 | 14.37 ± 0.34 | 10.57 ± 0.76 |
| `random` | 11.85 ± 0.05 | 9.43 ± 0.08 | 13.72 ± 0.63 | 11.58 ± 0.65 | 13.90 ± 0.18 | 10.64 ± 0.17 |
| `visual_ppo_travel` | 11.07 ± 0.05 | **10.49 ± 0.13** | 14.24 ± 0.16 | **13.54 ± 0.18** | 13.44 ± 0.44 | **12.49 ± 0.30** |

- **Vision beats blind geometry in ablation:** `visual_ppo_multiscene` beats identical-budget `attention_ppo_multiscene` by `+0.57 dB` on `truck` (3/3 seeds) and `+0.28 dB` zero-shot on unseen `train`.
- **Indoor rooms favor learned policies:** on cluttered `playroom`, both multi-scene models beat `coverage` and `farthest` by `+0.43` to `+0.64 dB` (and `random` by `+1.03` to `+1.25 dB`).
- **Travel-aware RL wins every scene on composite score:** `visual_ppo_travel` takes #1 on 3/3 seeds across all three scenes while cutting camera travel by `3.9×–5.3×`.

| Indoor `playroom` PSNR / SSIM | Indoor `playroom` Quality vs. Travel |
| :---: | :---: |
| ![Playroom PSNR and SSIM curves](docs/assets/playroom_psnr_ssim.png) | ![Playroom Pareto frontier](docs/assets/playroom_pareto.png) |

**Zero-shot unseen `train` held-out renders & L1 error maps:**

![Unseen train held-out render strip](docs/assets/train_render_strip.png)

Full tables, 95% bootstrap CIs, single-scene ablations, and protocol details are in [docs/empirical_report.md](docs/empirical_report.md).

## How many photos make a usable splat?

The RL environment trains only 80 iterations per photo from a random cloud, so episodes stay fast. That quick preview is not what a capture ends with. `viewfinder_gs.core.recon` runs the final step: a fresh 7,000-iteration 3DGS fit on exactly the captured photos, initialised from the SfM points that at least two *captured* photos observe. It never uses points seen only by photos the player didn't take, or by held-out views. On a 30-photo truck capture, the preview scores 15.8 dB; the final reconstruction of the same photos scores 21.0 dB.

A splat counts as **usable** when, on held-out views, its SSIM is at least 88% of the same scene rebuilt from every photo, its PSNR is within 4 dB of that, and no held-out view is broken. The worst-view floor is 15 dB, or 3 dB below the all-photos worst view if that is lower. With the hill-climbed recipe (`HD_RECIPE`) and the `fps` pose-coverage planner, measured over 2 seeds:

| Scene | All photos (PSNR / SSIM) | Photos needed for a usable splat |
|---|---|---|
| `truck` (outdoor object) | 25.1 dB / 0.898 | **30** (not at 25) |
| `playroom` (room) | 29.7 dB / 0.921 | **60** (not at 45) |
| `drjohnson` (room) | 28.6 dB / 0.895 | **90** (not at 75) |
| `train` (outdoor, never trained on) | 21.1 dB / 0.829 | **75** |

Which photos you take matters much less than how many: pose-coverage pickers land within about 0.4 dB of each other, and the main win is never leaving one side unphotographed. Most of the recipe gain came from the SfM-subset initialisation; the setting search moved scores by only ±0.2.

The **stop check** (`cross_check` and `stop_advice` in `core/recon.py`) holds back every 7th captured photo, rebuilds from the rest, and says "stop" once that self-check is good enough and has stopped improving. It was calibrated on 16 capture sequences across the 4 scenes and never said stop before a splat was usable. It is conservative, usually about 20 photos past the true minimum.

**Retraining the RL policy on the final splat** (`--final-recon-iters`) did not beat the simple `fps` planner. An 8-candidate hill-climb on Colab (6.7 compute units) accepted one candidate on the tuning seeds (+0.70 on PSNR + 0.5 × worst-view PSNR). On 16 untouched test runs at 30 photos, that gain shrank to +0.12 (z = 0.36) over the original checkpoint. Against `fps` it scored −0.28 (z = −0.5): better on `playroom` (+2.5), worse on `truck` (−1.2) and `drjohnson` (−2.2). So `fps` stays the default Planner. The RL checkpoints are useful mainly for rooms, where farthest-point picking at 30 photos leaves gaps.

## Colab tooling

Experiments run on Google Colab GPUs through the [`colab` CLI](https://pypi.org/project/google-colab-cli/). Colab allows 2 concurrent GPU sessions. Jobs run detached on the VM and are polled through a log file, because `colab exec` output streams drop on long jobs.

```bash
colab/run_smoke.sh T4                                   # Vulkan + perf-gs smoke test on a Colab GPU
python colab/batch.py tasks.json results.jsonl --workers 2   # fan experiment configs over workers
python colab/hillclimb.py init && python colab/hillclimb.py run --max-cu 60   # policy hill-climb
```

`colab/vm_setup.sh` installs a working NVIDIA Vulkan stack on the VM (it needs the `libnvidia-gl-*` package that matches the driver). `colab/select_eval.py`, `colab/recon_sweep.py` and `colab/recon_hillclimb.py` produced the photo-count, selector and recipe studies above. `colab/cv_calibrate.py` calibrated the stop rule. Training supports `--final-recon-iters N`, which rewards the policy for the final splat instead of the preview, plus `--init-ckpt` warm starts and `--budget-choices 20 30` for mixed photo budgets.

## Layout

```text
viewfinder-gs/
  src/viewfinder_gs/
    core/      SceneBundle, IncrementalGSTrainer (perf-gs), MockGSTrainer, final reconstruction (recon.py), visibility & render probes
    env/       ViewfinderEnv (Gymnasium), baselines, AttentionPointerNet, VisualPointerNet, Model Zoo
    arena/     Fixed-seed runner, replay tapes, statistical reports, viewfinder-arena CLI
    bridge/    LiveAdapter, local web UI & REST API, viewfinder-ui CLI
  examples/    Training & multi-scene evaluation scripts
  colab/       Colab GPU tooling: VM setup, batch runner, policy and recipe hill-climbs, studies
  scripts/     Bootstrap installer (scripts/setup.sh)
  docs/        Empirical report, zero-PyTorch export notes, and figures
  tests/       CPU-safe unit tests and @pytest.mark.gpu Vulkan tests
```

## Testing

```bash
# CPU-only unit tests (no Vulkan GPU or datasets required)
.venv/bin/pytest -m "not gpu" -v

# Full suite including real Vulkan perf-gs tests
.venv/bin/pytest tests/ -v
```

## License

MIT ([LICENSE](LICENSE)). Third-party attribution for `electronicarts/perf-gs` (BSD 3-Clause) and the Tanks & Temples / Deep Blending datasets is in [NOTICE.md](NOTICE.md).
