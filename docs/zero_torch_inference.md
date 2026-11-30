# Zero-PyTorch Policy Inference & Export Architecture

> **Design principle:** *Train in PyTorch, infer anywhere without PyTorch.*

`viewfinder-gs` already splits heavy 3DGS compute from PyTorch — `third_party/perf-gs` runs Slang shaders directly on Vulkan/Metal via `slangpy`, so [`core/trainer.py`](../src/viewfinder_gs/core/trainer.py) has **zero `torch` imports** and [`pyproject.toml`](../pyproject.toml) isolates `torch` inside the optional `[rl]` extra.

While PyTorch remains the right tool for **training** (`AttentionPPOTrainer` in [`env/attention_policy.py`](../src/viewfinder_gs/env/attention_policy.py), where each real-GPU environment step is dominated by ~600 ms of 3DGS optimization rather than ~1 ms of policy backprop), requiring a multi-hundred-MB PyTorch runtime just to run **inference** in `arena`, `bridge`, the browser HUD, or a native mobile/C++ app is unnecessary overhead.

---

## Why `AttentionPointerNet` Is Ideal for Native / Torch-Free Inference

[`AttentionPointerNet`](../src/viewfinder_gs/env/attention_policy.py) is a compact, permutation-equivariant Set-Transformer whose **actor forward pass** uses only four primitive ops (`Linear`, `LayerNorm`, `GELU`, and unmasked multi-head self-attention) and drops `value_head` completely at inference time.

For the default architecture (`feat_dim=14`, `global_dim=6`, `d_model=64`, `n_heads=4`, `n_layers=2`, `ffn_mult=2`):

| Component | Operations | Parameters |
| :--- | :--- | ---: |
| `token_encoder` | `Linear(14→64) → LN → GELU → Linear(64→64)` | 5,248 |
| `global_film` | `Linear(6→64) → GELU → Linear(64→128)` | 8,768 |
| `blocks[0..1]` (×2) | Pre-LN `MHA(64, 4h)` + Pre-LN `FFN(64→128→64)` | 66,944 |
| `ln_out` | `LayerNorm(64)` | 128 |
| `actor_head` | `Linear(64→64) → GELU → Linear(64→1)` | 4,225 |
| **Total actor** | **Inference-only (no `value_head`)** | **85,313** |

- **Weight footprint:** **333 KiB** in `float32` (**167 KiB** in `float16`).
- **Variable cardinality:** Works unchanged for any candidate count `N` (`truck` `N=219`, `train` `N=263`, `LiveAdapter` ring `N=24`).
- **Ops simplicity:** No positional embeddings, no causal mask, no KV cache, no convolutions, no dynamic control flow.

---

## 1. PyTorch → Portable Weight Exporter (`.npz` and `.bin` + JSON)

Add a lightweight export module (e.g. `src/viewfinder_gs/env/export_policy.py` + CLI) that converts a PyTorch checkpoint (`AttentionPPOTrainer.save(...)` `.pt`) into two framework-free actor-only artifacts:

1. **`.npz` (Python / NumPy deployment)**
   - Contains `arch_json` (UTF-8 JSON string of `arch_config()` plus `format_version` and `dtype`) and flat float32/float16 numpy arrays for the actor tensors only (`value_head.*` stripped).
2. **`.bin` + `.json` manifest (Browser JS/WebGPU/WASM & C++/Metal/Vulkan/Slang deployment)**
   - `<name>.json`: architecture config (`feat_dim`, `global_dim`, `d_model`, `n_heads`, `n_layers`, `ffn_mult`, `dtype`, `eps=1e-5`) and ordered tensor table (`name`, `shape`, `byte_offset`, `byte_length`).
   - `<name>.bin`: contiguous little-endian raw `float32` (or `float16`) payload, 16-byte aligned per tensor so it can be `mmap`'d directly into C++, Metal/Vulkan storage buffers, or a `Float32Array` in JS with zero parsing overhead.

### Canonical Tensor Keys

All backends consume the exact same actor keys (matching PyTorch `AttentionPointerNet.state_dict()` names with `value_head.*` omitted):

- `token_encoder.0.{weight,bias}`, `token_encoder.1.{weight,bias}`, `token_encoder.3.{weight,bias}`
- `global_film.0.{weight,bias}`, `global_film.2.{weight,bias}`
- For each layer `i in 0..n_layers-1`:
  - `blocks.{i}.ln1.{weight,bias}`
  - `blocks.{i}.attn.in_proj_weight`, `blocks.{i}.attn.in_proj_bias`
  - `blocks.{i}.attn.out_proj.{weight,bias}`
  - `blocks.{i}.ln2.{weight,bias}`
  - `blocks.{i}.ffn.0.{weight,bias}`, `blocks.{i}.ffn.2.{weight,bias}`
- `ln_out.{weight,bias}`
- `actor_head.0.{weight,bias}`, `actor_head.2.{weight,bias}`

### Exact Inference Math (Parity Contract)

Every zero-torch backend must implement the exact forward pass of `AttentionPointerNet.forward`:

1. **Feature adaptation:** Zero-pad or truncate `candidate_features` to `(N, feat_dim)` and `global_state` to `(global_dim,)` (matching `_adapt_candidate_features` / `_adapt_global_state` so a 14-feature checkpoint runs cleanly on 10-feature `LiveAdapter` observations).
2. **LayerNorm:** `y = (x - mean) / sqrt(var + 1e-5) * weight + bias` (population variance, `ddof=0`).
3. **GELU:** Exact `0.5 * x * (1 + erf(x / sqrt(2)))` (PyTorch default `nn.GELU(approximate="none")`).
4. **FiLM conditioning:** `gamma, beta = split(global_film(global_state), 2)`, then `h = h * (1.0 + gamma) + beta`.
5. **Pre-LN Multi-Head Self-Attention:** Project `[Q, K, V]` from `in_proj_weight`/`in_proj_bias`, reshape to `(n_heads, N, head_dim)`, compute `softmax(Q @ K.T / sqrt(head_dim)) @ V`, concatenate heads, apply `out_proj`, and add residual.
6. **Masking & action selection:** Fill masked entries (`~action_mask`) with `-1e9` and return `argmax(masked_logits)` (deterministic mode).

---

## 2. Clean Integration into `BasePolicy` & `make_policy`

Because `arena`, `bridge`, and `env` all program against [`BasePolicy`](../src/viewfinder_gs/env/baselines.py) (`select_action(obs, action_mask) -> int` and `reset(seed)`), a torch-free backend plugs in without touching any training or evaluation loop:

- Add `NumpyAttentionPolicy` (e.g. in `src/viewfinder_gs/env/numpy_policy.py`), importing **only `numpy` and stdlib**.
- Register a new policy spec in [`make_policy`](../src/viewfinder_gs/env/baselines.py):
  - `attention:<checkpoint.pt>` — existing PyTorch `AttentionPointerPolicy` (requires `[rl]` extra).
  - `attention-np:<weights.npz>` (or auto-dispatching `.npz` inside `attention:<path>`) — zero-torch `NumpyAttentionPolicy` (works with base install only).

This lets both `viewfinder_gs.arena.cli` and `viewfinder_gs.bridge.server` run trained RL policies in environments where `torch` is not installed at all.

---

## 3. Target Runtime Backends (Incremental Roadmap)

| Target | Artifact | Dependencies | Where It Fits in `viewfinder-gs` | Expected Latency (`N=24..250`) |
| :--- | :--- | :--- | :--- | :--- |
| **1. Pure NumPy (`NumpyAttentionPolicy`)** | `.npz` (~333 KiB) | `numpy` only (already in base deps) | `arena` eval & `bridge/server.py` without installing `torch` | `< 0.5 ms` CPU |
| **2. Browser JS / WebGPU / WASM** | `.bin` + `.json` (~167–333 KiB) | None (runs directly in phone/desktop browser) | Client-side policy execution inside [`bridge/hud.py`](../src/viewfinder_gs/bridge/hud.py) — zero server round-trip for pose coaching | `< 1 ms` in browser |
| **3. Native C++ + Metal / Vulkan / Slang CLI or lib** | `.bin` + `.json` (~167–333 KiB) | C++17 + Metal / Vulkan / Slang (or CoreML on iOS) | Embedded iOS/ARKit capture coach or an all-native `perf-gs` + policy loop keeping visibility features and scoring on-GPU | `< 0.1 ms` GPU / CPU |

---

## 4. Verification Plan (When Implemented)

1. **Numerical parity test (`tests/test_zero_torch_inference.py`):**
   - Export a random-init and a trained `AttentionPointerNet` to `.npz` and `.bin`+`.json`.
   - Assert `max(abs(logits_torch - logits_numpy)) < 1e-5` across varying `N` (`N=1`, `N=24`, `N=219`), both `feat_dim=10` and `feat_dim=14`, and random masks.
   - Assert identical selected actions and permutation equivariance under random candidate shuffles.
2. **Import-isolation test:**
   - Run `NumpyAttentionPolicy` in a subprocess with `torch` blocked via `sys.modules["torch"] = None` to prove zero accidental PyTorch imports.
3. **End-to-end smoke test:**
   - Run `make_policy("attention-np:...")` through both `LiveAdapter` and `arena.runner` without `[rl]` installed.
