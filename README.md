# viewfinder-gs

An open-source **Active View Planning (Next-Best-View) RL sandbox**, benchmark arena, and interactive live capture coach built on [`electronicarts/perf-gs`](https://github.com/electronicarts/perf-gs).

Given a fixed photo budget (e.g., 15 views) and an unspoiled zero-prior 3D Gaussian Splatting initialization, an agent incrementally selects the next camera viewpoint, trains 3DGS on the captured set, and is evaluated on strictly held-out views (`PSNR`, `SSIM`, and normalized camera travel).

![Viewfinder-GS Interactive Capture Coach and Live 3DGS UI](docs/assets/viewfinder_ui.png)

## Quick Setup

Clone and install `perf-gs` + `viewfinder-gs` in two commands:

```bash
./scripts/setup.sh
.venv/bin/python third_party/perf-gs/scripts/data/download_tandt_db.py --set tandt --dest datasets
```

*(macOS Apple Silicon requires `brew install molten-vk vulkan-loader`. To also download the Deep Blending indoor rooms `playroom` and `drjohnson`, pass `--set db`.)*

## Quickstart

### 1. Interactive Live UI (`viewfinder-ui`)

Launch the local web HUD — supports real-time 3DGS reconstruction, policy switching, Model Zoo auto-discovery, and a human-vs-AI capture mode:

```bash
# Immediate CPU synthetic-ring demo (no datasets required)
.venv/bin/viewfinder-ui

# Real Vulkan GPU 3DGS on a COLMAP scene with auto-discovered checkpoints
.venv/bin/viewfinder-ui --scene datasets/tandt/truck --backend perf-gs --models-dir outputs/models
```

### 2. Fixed-Seed Benchmark Arena (`viewfinder-arena`)

Run deterministic, paired-seed evaluations across heuristic baselines and learned checkpoints, outputting JSON episode tapes, milestone render strips, and Markdown leaderboards:

```bash
.venv/bin/viewfinder-arena \
  --scene datasets/tandt/truck \
  --policies random farthest coverage uncertainty \
  --models-dir outputs/models \
  --budget 15 --seeds 0 1 2 --backend perf-gs
```

### 3. Gymnasium RL Environment (`gym.make`)

Importing `viewfinder_gs` registers two Gymnasium environments:

- **`Viewfinder-v0`**: 10-dim geometric candidate features (`Discrete(N)` + `action_masks()`).
- **`ViewfinderVisual-v0`**: 14-dim geometry + 3DGS visibility features plus zero-leakage candidate render probes (`36×64` RGB thumbnails + blur/hole quality stats).

```python
import gymnasium as gym
import viewfinder_gs  # registers Viewfinder-v0 and ViewfinderVisual-v0

env = gym.make(
    "ViewfinderVisual-v0",
    scene_path="datasets/tandt/truck",
    backend="perf-gs",          # or "mock" for sub-millisecond CPU prototyping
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

## Model Zoo & Multi-Scene Training

Policies use permutation-equivariant attention pointer architectures (`AttentionPointerNet` and render-conditioned `VisualPointerNet`) that transfer zero-shot across scenes with different candidate pool sizes (`N`). Any `.pt` or `.zip` checkpoint placed in `--models-dir` (default `outputs/models/`) is automatically discovered by both `viewfinder-ui` and `viewfinder-arena`.

Train a multi-scene `VisualPointerNet` across outdoor and indoor COLMAP scenes:

```bash
.venv/bin/python examples/train_multi_scene.py \
  --scenes datasets/tandt/truck datasets/db/playroom datasets/db/drjohnson \
  --arch visual --travel-cost 0.0 \
  --bc-episodes 12 --ppo-episodes 15 \
  --out outputs/models/visual_ppo_multiscene.pt
```

Reproduce the full 3-scene paired-seed evaluation (unseen `train`, indoor `playroom`, outdoor `truck`):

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

## Multi-Scene Benchmark Results (Zero-Prior `random_cloud`, Real GPU `perf-gs`)

All models were trained on `{truck, playroom, drjohnson}` and evaluated across 3 paired seeds (`0, 1, 2`, 15-view budget, 80 SlangPy steps/view, `downsample=4`, `sh_degree=1`) on real Vulkan/MoltenVK `perf-gs`. **`train` is strictly held out** (never seen during training). Values are mean ± sample std (`ddof=1`); `Score = Final PSNR - 0.25 · Travel_norm`.

| Policy | Unseen `train` PSNR (dB) | Unseen `train` Score (`λ=0.25`) | Indoor `playroom` PSNR (dB) | Indoor `playroom` Score (`λ=0.25`) | Outdoor `truck` PSNR (dB) | Outdoor `truck` Score (`λ=0.25`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `coverage` | **12.23 ± 0.15** | 9.14 ± 0.13 | 14.33 ± 0.71 | 11.51 ± 0.65 | **14.49 ± 0.27** | 10.84 ± 0.28 |
| `farthest` | **12.23 ± 0.20** | 8.98 ± 0.34 | 14.29 ± 0.55 | 11.10 ± 0.45 | 14.43 ± 0.10 | 10.41 ± 0.18 |
| `visual_ppo_multiscene` | 12.16 ± 0.19 | 9.24 ± 0.18 | 14.76 ± 0.27 | 12.09 ± 0.11 | 14.47 ± 0.13 | 11.01 ± 0.23 |
| `attention_ppo_multiscene` | 11.87 ± 0.30 | 9.42 ± 0.43 | **14.97 ± 0.39** | 12.03 ± 0.51 | 13.89 ± 0.11 | 10.68 ± 0.08 |
| `uncertainty` | 11.70 ± 0.16 | 8.77 ± 0.51 | 14.89 ± 0.33 | 12.10 ± 0.05 | 14.37 ± 0.34 | 10.57 ± 0.76 |
| `random` | 11.85 ± 0.05 | 9.43 ± 0.08 | 13.72 ± 0.63 | 11.58 ± 0.65 | 13.90 ± 0.18 | 10.64 ± 0.17 |
| `visual_ppo_travel` | 11.07 ± 0.05 | **10.49 ± 0.13** | 14.24 ± 0.16 | **13.54 ± 0.18** | 13.44 ± 0.44 | **12.49 ± 0.30** |

- **Render-conditioned probing (`visual_ppo_multiscene`)** avoids cross-domain degradation on outdoor scenes (`+0.57 dB` over geometry-only `attention_ppo_multiscene` on `truck`, `+0.28 dB` zero-shot on unseen `train`) while staying within `0.02–0.07 dB` of the top pure-quality heuristic.
- **Travel-aware vision (`visual_ppo_travel`)** ranks #1 on composite score (`PSNR - 0.25 · Travel_norm`) on 3/3 seeds across every scene, cutting camera travel by `3.9×–5.3×` relative to `coverage`.
- On indoor `playroom`, geometry-only `attention_ppo_multiscene` (`14.97 dB`) and `uncertainty` (`14.89 dB`) remain slightly ahead on raw PSNR.

| Indoor `playroom` PSNR / SSIM Progression | Indoor `playroom` Quality vs. Travel Pareto |
| :---: | :---: |
| ![Playroom PSNR and SSIM curves](docs/assets/playroom_psnr_ssim.png) | ![Playroom Pareto frontier](docs/assets/playroom_pareto.png) |

**Zero-shot unseen `train` held-out render & error-map comparison:**

![Unseen train held-out render strip](docs/assets/train_render_strip.png)

Full tables, paired 95% bootstrap confidence intervals, single-scene ablations, and protocol details are documented in [docs/empirical_report.md](docs/empirical_report.md).

## Repository Layout

```text
viewfinder-gs/
  src/viewfinder_gs/
    core/      SceneBundle, IncrementalGSTrainer (perf-gs), MockGSTrainer, visibility & render probes
    env/       ViewfinderEnv (Gymnasium), baselines, AttentionPointerNet, VisualPointerNet, Model Zoo
    arena/     Fixed-seed benchmark runner, replay tapes, statistical reports, viewfinder-arena CLI
    bridge/    LiveAdapter, local web HUD & REST API, viewfinder-ui CLI
  examples/    Training & multi-scene evaluation scripts
  scripts/     Reproducible environment setup (scripts/setup.sh)
  docs/        Empirical report, zero-PyTorch export design, and verified figures
  tests/       CPU-safe unit tests and @pytest.mark.gpu Vulkan integration tests
```

## Documentation

- [Empirical Benchmark Report](docs/empirical_report.md) — full single-scene, zero-prior, and multi-scene visual vs. geometry results with paired bootstrap CIs.
- [Zero-PyTorch Policy Inference & Export](docs/zero_torch_inference.md) — architecture for exporting compact pointer-network checkpoints for torch-free NumPy/WebGPU/native inference.

## Testing

```bash
# CPU-only unit tests (runs without Vulkan GPU or downloaded datasets)
.venv/bin/pytest -m "not gpu" -v

# Full suite including real Vulkan perf-gs integration tests
.venv/bin/pytest tests/ -v
```

## License & Attribution

`viewfinder-gs` is released under the [MIT License](LICENSE).
See [NOTICE.md](NOTICE.md) for third-party attribution covering `electronicarts/perf-gs` (BSD 3-Clause) and the Tanks and Temples / Deep Blending datasets.
