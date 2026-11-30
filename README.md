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
```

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

## Layout

```text
viewfinder-gs/
  src/viewfinder_gs/
    core/      SceneBundle, IncrementalGSTrainer (perf-gs), MockGSTrainer, visibility & render probes
    env/       ViewfinderEnv (Gymnasium), baselines, AttentionPointerNet, VisualPointerNet, Model Zoo
    arena/     Fixed-seed runner, replay tapes, statistical reports, viewfinder-arena CLI
    bridge/    LiveAdapter, local web UI & REST API, viewfinder-ui CLI
  examples/    Training & multi-scene evaluation scripts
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
