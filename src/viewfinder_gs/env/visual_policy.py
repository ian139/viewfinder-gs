"""Vision-conditioned Set-Transformer Pointer Network, Multi-Scene PPO Trainer, and Policy.

`VisualPointerNet` extends permutation-equivariant active-view planning with a
lightweight Conv2d encoder over live 3DGS candidate render probes plus 4
self-supervised render-quality statistics. Unprobed candidates receive a learned
`unprobed_vis_embed` vector so every candidate in `Discrete(N)` is scored,
strictly preserving permutation equivariance and variable-N zero-shot transfer.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from viewfinder_gs.core.render_probe import VISUAL_STAT_DIM
from viewfinder_gs.env.attention_policy import (
    _adapt_candidate_features,
    _adapt_global_state,
    _masked_mean_max,
    _ortho_init,
    _SetAttentionBlock,
)
from viewfinder_gs.env.features import CANDIDATE_FEATURE_DIM_RECON, GLOBAL_STATE_DIM


def _adapt_probe_stats(
    probe_stats: np.ndarray | None,
    n_candidates: int,
    expected_dim: int,
) -> np.ndarray:
    """Adapt optional `(N, S)` probe stats to `(N, expected_dim)` float32."""
    if probe_stats is None:
        return np.zeros((n_candidates, expected_dim), dtype=np.float32)
    arr = np.asarray(probe_stats, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] != n_candidates:
        raise ValueError(
            f"Expected probe_stats shape ({n_candidates}, S), got {arr.shape}."
        )
    s_in = arr.shape[1]
    if s_in == expected_dim:
        return arr
    if s_in > expected_dim:
        return arr[:, :expected_dim].copy()
    pad = np.zeros((n_candidates, expected_dim - s_in), dtype=np.float32)
    return np.concatenate([arr, pad], axis=1)


class _ProbeConvEncoder(nn.Module):
    """Lightweight 3-layer Conv2d + AdaptiveAvgPool2d encoder: `(B, 3, H, W) -> (B, d_vis)`."""

    def __init__(self, d_vis: int = 32) -> None:
        super().__init__()
        self.d_vis = int(d_vis)
        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(32, self.d_vis, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.proj = nn.Sequential(
            nn.Flatten(1),
            nn.LayerNorm(self.d_vis),
            nn.Linear(self.d_vis, self.d_vis),
        )
        for m in self.conv:
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        _ortho_init(self.proj[2], gain=np.sqrt(2.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.conv(x))


class VisualPointerNet(nn.Module):
    """Vision-conditioned permutation-equivariant Set-Transformer Pointer Actor-Critic.

    Properties:
    - Encodes only the `K` probed candidate renders in one fast CNN batch, then
      scatters those embeddings into `(B, N, d_vis)` alongside a learned
      `unprobed_vis_embed` for unprobed candidates.
    - Works for ANY candidate set size `N >= 1` and ANY probe count `K >= 0`
      (including `probe_images=None` when called from a pure-pose `LiveAdapter`).
    - Actor logits are strictly permutation-equivariant; critic `V(s)` is
      strictly permutation-invariant.
    """

    def __init__(
        self,
        feat_dim: int = CANDIDATE_FEATURE_DIM_RECON,
        global_dim: int = GLOBAL_STATE_DIM,
        visual_stat_dim: int = VISUAL_STAT_DIM,
        d_vis: int = 32,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        ffn_mult: int = 2,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads}).")

        self.feat_dim = int(feat_dim)
        self.global_dim = int(global_dim)
        self.visual_stat_dim = int(visual_stat_dim)
        self.d_vis = int(d_vis)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)
        self.ffn_mult = int(ffn_mult)

        self.visual_encoder = _ProbeConvEncoder(d_vis=self.d_vis)
        self.unprobed_vis_embed = nn.Parameter(torch.empty(self.d_vis))
        nn.init.normal_(self.unprobed_vis_embed, mean=0.0, std=0.02)

        token_in_dim = self.feat_dim + self.visual_stat_dim + self.d_vis
        self.token_encoder = nn.Sequential(
            nn.Linear(token_in_dim, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )
        for m in self.token_encoder:
            _ortho_init(m, gain=np.sqrt(2.0))

        self.global_film = nn.Sequential(
            nn.Linear(self.global_dim, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, 2 * self.d_model),
        )
        _ortho_init(self.global_film[0], gain=np.sqrt(2.0))
        _ortho_init(self.global_film[2], gain=0.05)

        self.blocks = nn.ModuleList(
            [
                _SetAttentionBlock(self.d_model, self.n_heads, ffn_mult=self.ffn_mult)
                for _ in range(self.n_layers)
            ]
        )
        self.ln_out = nn.LayerNorm(self.d_model)

        self.actor_head = nn.Sequential(
            nn.Linear(self.d_model + self.feat_dim + self.visual_stat_dim, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, 1),
        )
        _ortho_init(self.actor_head[0], gain=np.sqrt(2.0))
        _ortho_init(self.actor_head[2], gain=0.01)

        value_in_dim = 4 * self.d_model + self.global_dim
        self.value_head = nn.Sequential(
            nn.Linear(value_in_dim, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, 1),
        )
        _ortho_init(self.value_head[0], gain=np.sqrt(2.0))
        _ortho_init(self.value_head[2], gain=1.0)

    def arch_config(self) -> dict[str, int]:
        return {
            "feat_dim": self.feat_dim,
            "global_dim": self.global_dim,
            "visual_stat_dim": self.visual_stat_dim,
            "d_vis": self.d_vis,
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "n_layers": self.n_layers,
            "ffn_mult": self.ffn_mult,
        }

    def _scatter_visual_embeddings(
        self,
        batch_size: int,
        n_candidates: int,
        device: torch.device,
        dtype: torch.dtype,
        probe_images: torch.Tensor | None,
        probe_indices: torch.Tensor | None,
    ) -> torch.Tensor:
        """Encode valid probe images in one batch and scatter into `(B, N, d_vis)`."""
        base = self.unprobed_vis_embed.to(device=device, dtype=dtype)
        vis_embed = base.view(1, 1, self.d_vis).expand(batch_size, n_candidates, self.d_vis).clone()

        if probe_images is None or probe_indices is None or probe_images.shape[1] == 0:
            return vis_embed

        idx = probe_indices.to(device=device, dtype=torch.long)
        valid_mask = (idx >= 0) & (idx < n_candidates)
        if not bool(valid_mask.any().item()):
            return vis_embed

        k_slots = probe_images.shape[1]
        c, h, w = probe_images.shape[2], probe_images.shape[3], probe_images.shape[4]
        flat_imgs = probe_images.to(device=device, dtype=dtype).reshape(batch_size * k_slots, c, h, w)
        flat_valid = valid_mask.reshape(-1)
        encoded_valid = self.visual_encoder(flat_imgs[flat_valid]).to(dtype=dtype)

        batch_ids = (
            torch.arange(batch_size, device=device, dtype=torch.long)
            .unsqueeze(1)
            .expand(batch_size, k_slots)[valid_mask]
        )
        cand_ids = idx[valid_mask]
        return vis_embed.index_put((batch_ids, cand_ids), encoded_valid)

    def forward(
        self,
        candidate_features: torch.Tensor,
        global_state: torch.Tensor,
        action_mask: torch.Tensor,
        *,
        probe_images: torch.Tensor | None = None,
        probe_indices: torch.Tensor | None = None,
        probe_stats: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute masked pointer logits `(B, N)` and scalar values `(B,)`."""
        batch_size, n_candidates, _ = candidate_features.shape
        device = candidate_features.device
        dtype = candidate_features.dtype

        if probe_stats is None:
            stats_t = torch.zeros(
                (batch_size, n_candidates, self.visual_stat_dim),
                device=device,
                dtype=dtype,
            )
        else:
            stats_t = probe_stats.to(device=device, dtype=dtype)

        vis_embed = self._scatter_visual_embeddings(
            batch_size=batch_size,
            n_candidates=n_candidates,
            device=device,
            dtype=dtype,
            probe_images=probe_images,
            probe_indices=probe_indices,
        )

        token_in = torch.cat([candidate_features, stats_t, vis_embed], dim=-1)
        h = self.token_encoder(token_in)

        film = self.global_film(global_state)
        gamma, beta = torch.chunk(film, 2, dim=-1)
        h = h * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)

        for block in self.blocks:
            h = block(h)
        h = self.ln_out(h)

        actor_in = torch.cat([h, candidate_features, stats_t], dim=-1)
        raw_logits = self.actor_head(actor_in).squeeze(-1)
        mask_bool = action_mask.to(dtype=torch.bool)
        masked_logits = raw_logits.masked_fill(~mask_bool, -1e9)

        uncap_mean, uncap_max = _masked_mean_max(h, mask_bool)
        cap_mean, cap_max = _masked_mean_max(h, ~mask_bool)
        val_in = torch.cat([uncap_mean, uncap_max, cap_mean, cap_max, global_state], dim=-1)
        value = self.value_head(val_in).squeeze(-1)
        return masked_logits, value

    def get_action_and_value(
        self,
        candidate_features: torch.Tensor,
        global_state: torch.Tensor,
        action_mask: torch.Tensor,
        *,
        probe_images: torch.Tensor | None = None,
        probe_indices: torch.Tensor | None = None,
        probe_stats: torch.Tensor | None = None,
        action: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample (or evaluate) masked action along with log_prob, entropy, and value."""
        masked_logits, value = self.forward(
            candidate_features,
            global_state,
            action_mask,
            probe_images=probe_images,
            probe_indices=probe_indices,
            probe_stats=probe_stats,
        )
        dist = Categorical(logits=masked_logits)
        if action is None:
            action = torch.argmax(masked_logits, dim=-1) if deterministic else dist.sample()
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        return action, log_prob, entropy, value


@dataclass
class VisualPPOConfig:
    """Hyperparameters for `VisualPPOTrainer`."""

    d_vis: int = 32
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    ffn_mult: int = 2
    lr: float = 1e-3
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    vf_clip_coef: float = 0.2
    ent_coef: float = 0.002
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    n_steps: int = 120
    batch_size: int = 32
    n_epochs: int = 4
    seed: int = 0
    device: str = "cpu"
    anneal_lr: bool = True


@dataclass
class _VisualTransition:
    """Single step stored for variable-N multi-scene PPO / BC updates."""

    cand: np.ndarray
    glob: np.ndarray
    mask: np.ndarray
    probe_images: np.ndarray | None
    probe_indices: np.ndarray | None
    probe_stats: np.ndarray
    action: int
    logp: float = 0.0
    value: float = 0.0
    adv: float = 0.0
    ret: float = 0.0


def _extract_visual_inputs(
    obs: dict[str, np.ndarray],
    model: VisualPointerNet,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray]:
    """Extract and adapt observation tensors, gracefully handling missing visual probes."""
    cand = _adapt_candidate_features(obs["candidate_features"], model.feat_dim)
    glob = _adapt_global_state(obs["global_state"], model.global_dim)
    n_candidates = cand.shape[0]

    raw_imgs = obs.get("probe_images")
    raw_idx = obs.get("probe_indices")
    raw_stats = obs.get("probe_stats")

    probe_images: np.ndarray | None = None
    probe_indices: np.ndarray | None = None
    if raw_imgs is not None and raw_idx is not None:
        imgs_arr = np.asarray(raw_imgs, dtype=np.float32)
        idx_arr = np.asarray(raw_idx, dtype=np.int64).reshape(-1)
        if imgs_arr.ndim == 4 and imgs_arr.shape[0] == idx_arr.shape[0] and imgs_arr.shape[0] > 0:
            probe_images = imgs_arr
            probe_indices = idx_arr

    probe_stats = _adapt_probe_stats(raw_stats, n_candidates, model.visual_stat_dim)
    return cand, glob, probe_images, probe_indices, probe_stats


class VisualPointerPolicy:
    """Inference wrapper implementing `BasePolicy` for a trained `VisualPointerNet`.

    Reads `obs["probe_images"]`, `obs["probe_indices"]`, and `obs["probe_stats"]`
    when provided (e.g. `ViewfinderEnv(include_visual_probes=True)` or live server
    probing), and gracefully falls back to `unprobed_vis_embed` + zero stats when
    called from a pure-pose observation without renders.
    """

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        *,
        model: VisualPointerNet | None = None,
        deterministic: bool = True,
        device: str = "cpu",
        name: str | None = None,
        seed: int | None = None,
    ) -> None:
        if model is None and checkpoint_path is None:
            raise ValueError("Provide either `checkpoint_path` or `model`.")

        self.device = torch.device(device)
        self.deterministic = bool(deterministic)
        self.metadata: dict[str, Any] = {}

        if model is not None:
            self.model = model.to(self.device)
            self.checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else None
        else:
            self.checkpoint_path = Path(checkpoint_path)  # type: ignore[arg-type]
            payload = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
            arch_cfg = payload.get("arch_config")
            if not isinstance(arch_cfg, dict):
                raise ValueError(
                    f"Checkpoint {self.checkpoint_path} is not a valid VisualPointerNet checkpoint "
                    f"(missing 'arch_config' dict)."
                )
            self.model = VisualPointerNet(**arch_cfg).to(self.device)
            self.model.load_state_dict(payload["model_state_dict"])
            self.metadata = dict(payload.get("metadata") or {})

        self.model.eval()
        self._seed = seed
        self._rng = torch.Generator(device=self.device)
        if seed is not None:
            self._rng.manual_seed(int(seed))

        if name is not None:
            self.name = name
        elif self.checkpoint_path is not None:
            self.name = f"visual:{self.checkpoint_path.stem}"
        else:
            self.name = "visual"

    @classmethod
    def from_model(
        cls,
        model: VisualPointerNet,
        *,
        deterministic: bool = True,
        device: str = "cpu",
        name: str = "visual",
    ) -> VisualPointerPolicy:
        return cls(model=model, deterministic=deterministic, device=device, name=name)

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self._seed = int(seed)
            self._rng.manual_seed(self._seed)

    @torch.no_grad()
    def predict_distribution(
        self,
        obs: dict[str, np.ndarray],
        action_mask: np.ndarray,
    ) -> tuple[np.ndarray, float]:
        """Return `(action_probs (N,), value_estimate)` for diagnostics and tests."""
        mask = np.asarray(action_mask, dtype=bool)
        if not np.any(mask):
            raise ValueError("No valid actions available in action_mask.")

        cand, glob, p_imgs, p_idx, p_stats = _extract_visual_inputs(obs, self.model)

        cand_t = torch.from_numpy(cand).unsqueeze(0).to(self.device)
        glob_t = torch.from_numpy(glob).unsqueeze(0).to(self.device)
        mask_t = torch.from_numpy(mask).unsqueeze(0).to(self.device)
        stats_t = torch.from_numpy(p_stats).unsqueeze(0).to(self.device)
        imgs_t = (
            torch.from_numpy(p_imgs).unsqueeze(0).to(self.device) if p_imgs is not None else None
        )
        idx_t = (
            torch.from_numpy(p_idx).unsqueeze(0).to(self.device) if p_idx is not None else None
        )

        logits, value = self.model(
            cand_t,
            glob_t,
            mask_t,
            probe_images=imgs_t,
            probe_indices=idx_t,
            probe_stats=stats_t,
        )
        probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy().astype(np.float32)
        return probs, float(value.squeeze(0).item())

    @torch.no_grad()
    def select_action(self, obs: dict[str, np.ndarray], action_mask: np.ndarray) -> int:
        mask = np.asarray(action_mask, dtype=bool)
        if not np.any(mask):
            raise ValueError("No valid actions available in action_mask.")

        probs, _ = self.predict_distribution(obs, mask)
        if self.deterministic:
            masked_probs = np.where(mask, probs, -1.0)
            chosen = int(np.argmax(masked_probs))
        else:
            probs_t = torch.from_numpy(np.where(mask, probs, 0.0))
            total = float(probs_t.sum().item())
            if total <= 0.0:
                valid = np.flatnonzero(mask)
                chosen = int(valid[0])
            else:
                probs_t = probs_t / total
                chosen = int(torch.multinomial(probs_t, num_samples=1, generator=self._rng).item())

        if not mask[chosen]:
            raise RuntimeError(
                f"VisualPointerPolicy selected masked action {chosen}; "
                f"valid count={int(mask.sum())}."
            )
        return chosen


class VisualPPOTrainer:
    """Self-contained PyTorch BC + Multi-Scene PPO trainer for `VisualPointerNet`.

    Supports training across heterogeneous scenes with different candidate counts `N`
    by bucketing minibatches by `(N, K, H, W)` without any padding distortion.
    """

    def __init__(
        self,
        feat_dim: int = CANDIDATE_FEATURE_DIM_RECON,
        global_dim: int = GLOBAL_STATE_DIM,
        visual_stat_dim: int = VISUAL_STAT_DIM,
        config: VisualPPOConfig | None = None,
    ) -> None:
        self.config = config or VisualPPOConfig()
        self.device = torch.device(self.config.device)

        torch.manual_seed(self.config.seed)
        np.random.seed(self.config.seed)

        self.model = VisualPointerNet(
            feat_dim=feat_dim,
            global_dim=global_dim,
            visual_stat_dim=visual_stat_dim,
            d_vis=self.config.d_vis,
            d_model=self.config.d_model,
            n_heads=self.config.n_heads,
            n_layers=self.config.n_layers,
            ffn_mult=self.config.ffn_mult,
        ).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.config.lr, eps=1e-5)
        self._episode_counter = 0

    def _compute_gae(
        self,
        rewards: np.ndarray,
        values: np.ndarray,
        dones: np.ndarray,
        next_value: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        t_len = len(rewards)
        advantages = np.zeros(t_len, dtype=np.float32)
        last_gae = 0.0
        for t in reversed(range(t_len)):
            next_non_terminal = 1.0 - float(dones[t])
            next_val = next_value if t == t_len - 1 else float(values[t + 1])
            delta = (
                float(rewards[t])
                + self.config.gamma * next_val * next_non_terminal
                - float(values[t])
            )
            last_gae = (
                delta + self.config.gamma * self.config.gae_lambda * next_non_terminal * last_gae
            )
            advantages[t] = last_gae
        returns = advantages + values
        return advantages, returns

    def _bucket_key(self, tr: _VisualTransition) -> tuple[int, int, int, int]:
        n = int(tr.cand.shape[0])
        if tr.probe_images is None:
            return (n, 0, 0, 0)
        return (n, int(tr.probe_images.shape[0]), int(tr.probe_images.shape[2]), int(tr.probe_images.shape[3]))

    def _collate_bucket(
        self,
        batch: list[_VisualTransition],
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        b_cand = torch.from_numpy(np.stack([t.cand for t in batch], axis=0)).to(self.device)
        b_glob = torch.from_numpy(np.stack([t.glob for t in batch], axis=0)).to(self.device)
        b_mask = torch.from_numpy(np.stack([t.mask for t in batch], axis=0)).to(self.device)
        b_stats = torch.from_numpy(np.stack([t.probe_stats for t in batch], axis=0)).to(self.device)

        if batch[0].probe_images is not None and batch[0].probe_indices is not None:
            b_imgs: torch.Tensor | None = torch.from_numpy(
                np.stack([t.probe_images for t in batch], axis=0)  # type: ignore[misc]
            ).to(self.device)
            b_pidx: torch.Tensor | None = torch.from_numpy(
                np.stack([t.probe_indices for t in batch], axis=0)  # type: ignore[misc]
            ).to(self.device)
        else:
            b_imgs = None
            b_pidx = None

        b_act = torch.tensor([t.action for t in batch], dtype=torch.long, device=self.device)
        b_logp = torch.tensor([t.logp for t in batch], dtype=torch.float32, device=self.device)
        b_val = torch.tensor([t.value for t in batch], dtype=torch.float32, device=self.device)
        b_adv = torch.tensor([t.adv for t in batch], dtype=torch.float32, device=self.device)
        b_ret = torch.tensor([t.ret for t in batch], dtype=torch.float32, device=self.device)
        return b_cand, b_glob, b_mask, b_imgs, b_pidx, b_stats, b_act, b_logp, b_val, b_adv, b_ret

    def _ppo_update(
        self,
        transitions: list[_VisualTransition],
        *,
        n_epochs: int,
        batch_size: int,
        ent_coef: float,
    ) -> dict[str, float]:
        if not transitions:
            return {"pg_loss": 0.0, "v_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0}

        self.model.train()
        advs = np.asarray([t.adv for t in transitions], dtype=np.float32)
        if advs.size > 1:
            mean_a = float(np.mean(advs))
            std_a = float(np.std(advs)) + 1e-8
            for tr in transitions:
                tr.adv = (tr.adv - mean_a) / std_a

        buckets: dict[tuple[int, int, int, int], list[_VisualTransition]] = defaultdict(list)
        for tr in transitions:
            buckets[self._bucket_key(tr)].append(tr)
        bucket_keys = list(buckets.keys())

        pg_losses: list[float] = []
        v_losses: list[float] = []
        entropies: list[float] = []
        approx_kls: list[float] = []

        rng = np.random.default_rng(self.config.seed + self._episode_counter)
        for _ in range(int(n_epochs)):
            key_order = rng.permutation(len(bucket_keys))
            for k_idx in key_order:
                items = buckets[bucket_keys[int(k_idx)]]
                n_items = len(items)
                eff_bs = max(1, min(int(batch_size), n_items))
                inds = rng.permutation(n_items)
                for start in range(0, n_items, eff_bs):
                    mb_items = [items[int(i)] for i in inds[start : start + eff_bs]]
                    (
                        b_cand,
                        b_glob,
                        b_mask,
                        b_imgs,
                        b_pidx,
                        b_stats,
                        b_act,
                        b_logp,
                        b_val,
                        b_adv,
                        b_ret,
                    ) = self._collate_bucket(mb_items)

                    _, new_logp, entropy, new_val = self.model.get_action_and_value(
                        b_cand,
                        b_glob,
                        b_mask,
                        probe_images=b_imgs,
                        probe_indices=b_pidx,
                        probe_stats=b_stats,
                        action=b_act,
                    )
                    log_ratio = new_logp - b_logp
                    ratio = torch.exp(log_ratio)

                    with torch.no_grad():
                        approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                        approx_kls.append(float(approx_kl))

                    pg_loss1 = -b_adv * ratio
                    pg_loss2 = -b_adv * torch.clamp(
                        ratio, 1.0 - self.config.clip_coef, 1.0 + self.config.clip_coef
                    )
                    pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                    v_clipped = b_val + torch.clamp(
                        new_val - b_val,
                        -self.config.vf_clip_coef,
                        self.config.vf_clip_coef,
                    )
                    v_loss = 0.5 * torch.max((new_val - b_ret) ** 2, (v_clipped - b_ret) ** 2).mean()
                    ent_loss = entropy.mean()
                    loss = pg_loss - float(ent_coef) * ent_loss + self.config.vf_coef * v_loss

                    self.optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
                    self.optimizer.step()

                    pg_losses.append(float(pg_loss.item()))
                    v_losses.append(float(v_loss.item()))
                    entropies.append(float(ent_loss.item()))

        return {
            "pg_loss": float(np.mean(pg_losses)) if pg_losses else 0.0,
            "v_loss": float(np.mean(v_losses)) if v_losses else 0.0,
            "entropy": float(np.mean(entropies)) if entropies else 0.0,
            "approx_kl": float(np.mean(approx_kls)) if approx_kls else 0.0,
        }

    def _rollout_episode(
        self,
        env: Any,
        *,
        seed: int,
    ) -> tuple[list[_VisualTransition], float, float]:
        """Run one complete episode on `env` and compute GAE advantages/returns."""
        obs, _ = env.reset(seed=seed)
        self._episode_counter += 1
        done = False
        ep_rew = 0.0
        info: dict[str, Any] = {}

        ep_transitions: list[_VisualTransition] = []
        rew_list: list[float] = []
        val_list: list[float] = []
        done_list: list[float] = []

        self.model.eval()
        while not done:
            mask = np.asarray(env.action_masks(), dtype=bool)
            cand, glob, p_imgs, p_idx, p_stats = _extract_visual_inputs(obs, self.model)

            with torch.no_grad():
                cand_t = torch.from_numpy(cand).unsqueeze(0).to(self.device)
                glob_t = torch.from_numpy(glob).unsqueeze(0).to(self.device)
                mask_t = torch.from_numpy(mask).unsqueeze(0).to(self.device)
                stats_t = torch.from_numpy(p_stats).unsqueeze(0).to(self.device)
                imgs_t = (
                    torch.from_numpy(p_imgs).unsqueeze(0).to(self.device)
                    if p_imgs is not None
                    else None
                )
                idx_t = (
                    torch.from_numpy(p_idx).unsqueeze(0).to(self.device)
                    if p_idx is not None
                    else None
                )
                act_t, logp_t, _, val_t = self.model.get_action_and_value(
                    cand_t,
                    glob_t,
                    mask_t,
                    probe_images=imgs_t,
                    probe_indices=idx_t,
                    probe_stats=stats_t,
                    deterministic=False,
                )

            act_int = int(act_t.item())
            obs, reward, terminated, truncated, info = env.step(act_int)
            done = bool(terminated or truncated)

            ep_transitions.append(
                _VisualTransition(
                    cand=cand,
                    glob=glob,
                    mask=mask,
                    probe_images=p_imgs,
                    probe_indices=p_idx,
                    probe_stats=p_stats,
                    action=act_int,
                    logp=float(logp_t.item()),
                    value=float(val_t.item()),
                )
            )
            rew_list.append(float(reward))
            val_list.append(float(val_t.item()))
            done_list.append(1.0 if done else 0.0)
            ep_rew += float(reward)

        adv_arr, ret_arr = self._compute_gae(
            np.asarray(rew_list, dtype=np.float32),
            np.asarray(val_list, dtype=np.float32),
            np.asarray(done_list, dtype=np.float32),
            0.0,
        )
        for tr, adv, ret in zip(ep_transitions, adv_arr, ret_arr):
            tr.adv = float(adv)
            tr.ret = float(ret)

        return ep_transitions, ep_rew, float(info.get("psnr", 0.0))

    def train(
        self,
        env: Any,
        total_timesteps: int,
        *,
        log_interval: int = 0,
    ) -> list[dict[str, float]]:
        """Train `VisualPointerNet` with PPO on a single `env`."""
        return self.train_multi_scene([env], total_timesteps=total_timesteps, log_interval=log_interval)

    def train_multi_scene(
        self,
        envs: Sequence[Any],
        total_timesteps: int,
        *,
        log_interval: int = 0,
    ) -> list[dict[str, float]]:
        """Train `VisualPointerNet` with PPO cycling across one or more heterogeneous scenes."""
        if not envs:
            raise ValueError("envs must be a non-empty sequence.")
        cfg = self.config
        n_steps = max(1, min(cfg.n_steps, int(total_timesteps)))
        num_updates = max(1, int(total_timesteps) // n_steps)

        recent_ep_rewards: list[float] = []
        recent_ep_psnrs: list[float] = []
        history: list[dict[str, float]] = []
        total_collected = 0
        env_cursor = 0

        for update in range(1, num_updates + 1):
            if cfg.anneal_lr:
                frac = 1.0 - (update - 1.0) / float(max(num_updates, 1))
                lr_now = max(cfg.lr * 0.1, frac * cfg.lr)
                for pg in self.optimizer.param_groups:
                    pg["lr"] = lr_now

            transitions: list[_VisualTransition] = []
            while len(transitions) < n_steps:
                env = envs[env_cursor % len(envs)]
                env_cursor += 1
                ep_tr, ep_rew, ep_psnr = self._rollout_episode(
                    env,
                    seed=cfg.seed + self._episode_counter,
                )
                transitions.extend(ep_tr)
                recent_ep_rewards.append(ep_rew)
                recent_ep_psnrs.append(ep_psnr)

            total_collected += len(transitions)
            stats = self._ppo_update(
                transitions,
                n_epochs=cfg.n_epochs,
                batch_size=cfg.batch_size,
                ent_coef=cfg.ent_coef,
            )
            stats["update"] = float(update)
            stats["timesteps"] = float(total_collected)
            stats["mean_ep_reward"] = (
                float(np.mean(recent_ep_rewards[-10:])) if recent_ep_rewards else 0.0
            )
            stats["mean_ep_psnr"] = (
                float(np.mean(recent_ep_psnrs[-10:])) if recent_ep_psnrs else 0.0
            )
            history.append(stats)

            if log_interval > 0 and (update % log_interval == 0 or update == num_updates):
                print(
                    f"[VisualPPO] update {update:3d}/{num_updates} | "
                    f"steps={int(stats['timesteps']):5d} | "
                    f"ep_rew={stats['mean_ep_reward']:6.2f} | "
                    f"ep_psnr={stats['mean_ep_psnr']:5.2f} dB | "
                    f"ent={stats['entropy']:.3f}"
                )

        return history

    def behavior_clone(
        self,
        env: Any,
        expert_policy: Any,
        *,
        n_episodes: int = 8,
        n_epochs: int = 15,
        batch_size: int = 32,
        lr: float = 1e-3,
        seed_offset: int = 5000,
    ) -> dict[str, float]:
        """Warm-start actor & critic via behavior cloning on a single `env`."""
        return self.behavior_clone_multi_scene(
            [env],
            expert_policy,
            n_episodes=n_episodes,
            n_epochs=n_epochs,
            batch_size=batch_size,
            lr=lr,
            seed_offset=seed_offset,
        )

    def behavior_clone_multi_scene(
        self,
        envs: Sequence[Any],
        expert_policy: Any,
        *,
        n_episodes: int = 8,
        n_epochs: int = 15,
        batch_size: int = 32,
        lr: float = 1e-3,
        seed_offset: int = 5000,
    ) -> dict[str, float]:
        """Warm-start actor & critic via behavior cloning cycling across `envs`."""
        if not envs or n_episodes <= 0:
            return {"bc_loss": 0.0, "bc_acc": 0.0, "mean_ep_psnr": 0.0}

        transitions: list[_VisualTransition] = []
        ep_psnrs: list[float] = []

        for ep in range(int(n_episodes)):
            env = envs[ep % len(envs)]
            ep_seed = self.config.seed + seed_offset + ep
            obs, _ = env.reset(seed=ep_seed)
            expert_policy.reset(seed=ep_seed)
            done = False
            ep_tr: list[_VisualTransition] = []
            ep_rews: list[float] = []
            info: dict[str, Any] = {}

            while not done:
                mask = np.asarray(env.action_masks(), dtype=bool)
                cand, glob, p_imgs, p_idx, p_stats = _extract_visual_inputs(obs, self.model)
                act = int(expert_policy.select_action(obs, mask))
                obs, reward, terminated, truncated, info = env.step(act)
                done = bool(terminated or truncated)

                ep_tr.append(
                    _VisualTransition(
                        cand=cand,
                        glob=glob,
                        mask=mask,
                        probe_images=p_imgs,
                        probe_indices=p_idx,
                        probe_stats=p_stats,
                        action=act,
                    )
                )
                ep_rews.append(float(reward))

            running = 0.0
            for t in reversed(range(len(ep_rews))):
                running = ep_rews[t] + self.config.gamma * running
                ep_tr[t].ret = running
            transitions.extend(ep_tr)
            ep_psnrs.append(float(info.get("psnr", 0.0)))

        buckets: dict[tuple[int, int, int, int], list[_VisualTransition]] = defaultdict(list)
        for tr in transitions:
            buckets[self._bucket_key(tr)].append(tr)
        bucket_keys = list(buckets.keys())

        old_lrs = [pg["lr"] for pg in self.optimizer.param_groups]
        for pg in self.optimizer.param_groups:
            pg["lr"] = float(lr)

        rng = np.random.default_rng(self.config.seed + seed_offset)
        final_loss = 0.0
        final_acc = 0.0
        try:
            self.model.train()
            for _ in range(int(n_epochs)):
                epoch_losses: list[float] = []
                epoch_accs: list[float] = []
                key_order = rng.permutation(len(bucket_keys))
                for k_idx in key_order:
                    items = buckets[bucket_keys[int(k_idx)]]
                    n_items = len(items)
                    eff_bs = max(1, min(int(batch_size), n_items))
                    inds = rng.permutation(n_items)
                    for start in range(0, n_items, eff_bs):
                        mb_items = [items[int(i)] for i in inds[start : start + eff_bs]]
                        (
                            b_cand,
                            b_glob,
                            b_mask,
                            b_imgs,
                            b_pidx,
                            b_stats,
                            b_act,
                            _,
                            _,
                            _,
                            b_ret,
                        ) = self._collate_bucket(mb_items)

                        logits, values = self.model(
                            b_cand,
                            b_glob,
                            b_mask,
                            probe_images=b_imgs,
                            probe_indices=b_pidx,
                            probe_stats=b_stats,
                        )
                        ce_loss = nn.functional.cross_entropy(logits, b_act)
                        v_loss = 0.5 * nn.functional.mse_loss(values, b_ret)
                        loss = ce_loss + 0.1 * v_loss

                        self.optimizer.zero_grad()
                        loss.backward()
                        nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
                        self.optimizer.step()

                        with torch.no_grad():
                            preds = torch.argmax(logits, dim=-1)
                            acc = (preds == b_act).float().mean().item()
                        epoch_losses.append(float(ce_loss.item()))
                        epoch_accs.append(float(acc))
                final_loss = float(np.mean(epoch_losses)) if epoch_losses else 0.0
                final_acc = float(np.mean(epoch_accs)) if epoch_accs else 0.0
        finally:
            for pg, old_lr in zip(self.optimizer.param_groups, old_lrs):
                pg["lr"] = old_lr

        return {
            "bc_loss": final_loss,
            "bc_acc": final_acc,
            "mean_ep_psnr": float(np.mean(ep_psnrs)) if ep_psnrs else 0.0,
        }

    def finetune(
        self,
        env: Any,
        n_episodes: int,
        *,
        lr: float | None = None,
        n_epochs: int = 4,
        batch_size: int | None = None,
        ent_coef: float | None = None,
        update_every_episodes: int = 2,
        seed_offset: int = 1000,
    ) -> list[dict[str, float]]:
        """Stage-2 fine-tuning loop on a single `env`."""
        return self.finetune_multi_scene(
            [env],
            n_episodes=n_episodes,
            lr=lr,
            n_epochs=n_epochs,
            batch_size=batch_size,
            ent_coef=ent_coef,
            update_every_episodes=update_every_episodes,
            seed_offset=seed_offset,
        )

    def finetune_multi_scene(
        self,
        envs: Sequence[Any],
        n_episodes: int,
        *,
        lr: float | None = None,
        n_epochs: int = 4,
        batch_size: int | None = None,
        ent_coef: float | None = None,
        update_every_episodes: int = 2,
        seed_offset: int = 1000,
    ) -> list[dict[str, float]]:
        """Stage-2 PPO fine-tuning cycling across multiple real-GPU scenes."""
        if not envs or n_episodes <= 0:
            return []

        old_lrs = [pg["lr"] for pg in self.optimizer.param_groups]
        if lr is not None:
            for pg in self.optimizer.param_groups:
                pg["lr"] = float(lr)

        use_ent = self.config.ent_coef * 0.5 if ent_coef is None else float(ent_coef)
        use_bs = self.config.batch_size if batch_size is None else int(batch_size)
        chunk_size = max(1, min(int(update_every_episodes), int(n_episodes)))

        history: list[dict[str, float]] = []
        chunk_transitions: list[_VisualTransition] = []
        chunk_rewards: list[float] = []
        chunk_psnrs: list[float] = []

        try:
            for ep in range(int(n_episodes)):
                env = envs[ep % len(envs)]
                ep_tr, ep_rew, ep_psnr = self._rollout_episode(
                    env,
                    seed=self.config.seed + seed_offset + ep,
                )
                chunk_transitions.extend(ep_tr)
                chunk_rewards.append(ep_rew)
                chunk_psnrs.append(ep_psnr)

                if (ep + 1) % chunk_size == 0 or (ep + 1) == n_episodes:
                    stats = self._ppo_update(
                        chunk_transitions,
                        n_epochs=n_epochs,
                        batch_size=use_bs,
                        ent_coef=use_ent,
                    )
                    stats["episode"] = float(ep + 1)
                    stats["mean_ep_reward"] = float(np.mean(chunk_rewards))
                    stats["mean_ep_psnr"] = float(np.mean(chunk_psnrs))
                    history.append(stats)

                    chunk_transitions.clear()
                    chunk_rewards.clear()
                    chunk_psnrs.clear()
        finally:
            if lr is not None:
                for pg, old_lr in zip(self.optimizer.param_groups, old_lrs):
                    pg["lr"] = old_lr

        return history

    def save(
        self,
        path: str | Path,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        meta = dict(metadata or {})
        meta.setdefault("arch", "visual_pointer")
        payload = {
            "format_version": 2,
            "arch": "visual_pointer",
            "arch_config": self.model.arch_config(),
            "config": asdict(self.config),
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "metadata": meta,
        }
        torch.save(payload, out_path)
        return out_path

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        device: str = "cpu",
    ) -> VisualPPOTrainer:
        payload = torch.load(Path(path), map_location=device, weights_only=False)
        cfg_dict = dict(payload.get("config") or {})
        cfg_dict["device"] = device
        config = VisualPPOConfig(**cfg_dict)
        arch_cfg = payload["arch_config"]
        trainer = cls(
            feat_dim=int(arch_cfg["feat_dim"]),
            global_dim=int(arch_cfg["global_dim"]),
            visual_stat_dim=int(arch_cfg["visual_stat_dim"]),
            config=config,
        )
        trainer.model.load_state_dict(payload["model_state_dict"])
        if "optimizer_state_dict" in payload:
            trainer.optimizer.load_state_dict(payload["optimizer_state_dict"])
        return trainer

    def to_policy(
        self,
        *,
        deterministic: bool = True,
        name: str | None = None,
    ) -> VisualPointerPolicy:
        return VisualPointerPolicy.from_model(
            self.model,
            deterministic=deterministic,
            device=str(self.device),
            name=name or "visual",
        )
