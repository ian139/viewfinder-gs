"""Permutation-equivariant Set-Transformer Pointer Network & PPO Trainer.

Unlike fixed-N MLP policies that hardcode `candidate_features` shape `(N, F)`,
`AttentionPointerNet` operates over an unordered set of candidate viewpoints of
ANY cardinality `N`, enabling zero-shot cross-scene transfer (e.g., `truck` N=219
-> `train` N=263 -> `LiveAdapter` N=24).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from viewfinder_gs.env.features import CANDIDATE_FEATURE_DIM, GLOBAL_STATE_DIM


def _ortho_init(module: nn.Module, gain: float = np.sqrt(2.0)) -> None:
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight, gain=gain)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def _masked_mean_max(x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Permutation-invariant masked mean and max pooling over sequence dim=1.

    Args:
        x: `(B, N, D)` float tensor.
        mask: `(B, N)` bool tensor (True = include token in pool).

    Returns:
        `(mean_pool, max_pool)` each of shape `(B, D)`. When a batch element has
        zero True entries in `mask`, both pools return zeros (no NaNs / `-inf`).
    """
    mask_f = mask.unsqueeze(-1).to(dtype=x.dtype)  # (B, N, 1)
    counts = mask_f.sum(dim=1)  # (B, 1)
    has_any = counts > 0.0
    safe_counts = torch.where(has_any, counts, torch.ones_like(counts))
    mean_pool = (x * mask_f).sum(dim=1) / safe_counts

    neg_inf = torch.full_like(x, -1e9)
    masked_x = torch.where(mask.unsqueeze(-1), x, neg_inf)
    max_pool = masked_x.max(dim=1).values
    max_pool = torch.where(has_any, max_pool, torch.zeros_like(max_pool))
    return mean_pool, max_pool


class _SetAttentionBlock(nn.Module):
    """Pre-LN Multi-Head Self-Attention block with no positional encoding."""

    def __init__(self, d_model: int, n_heads: int, ffn_mult: int = 2) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=0.0,
            batch_first=True,
        )
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * ffn_mult),
            nn.GELU(),
            nn.Linear(d_model * ffn_mult, d_model),
        )
        for m in self.ffn:
            _ortho_init(m, gain=np.sqrt(2.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        x = x + self.ffn(self.ln2(x))
        return x


class AttentionPointerNet(nn.Module):
    """Permutation-equivariant Set-Transformer Pointer Actor-Critic.

    Properties:
    - Works for ANY candidate set size `N >= 1` at train or inference time.
    - Actor logits & action probabilities are strictly permutation-equivariant
      with respect to candidate ordering.
    - Value estimate `V(s)` is strictly permutation-invariant with respect to
      candidate ordering.
    """

    def __init__(
        self,
        feat_dim: int = CANDIDATE_FEATURE_DIM,
        global_dim: int = GLOBAL_STATE_DIM,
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
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)
        self.ffn_mult = int(ffn_mult)

        self.token_encoder = nn.Sequential(
            nn.Linear(self.feat_dim, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )
        for m in self.token_encoder:
            _ortho_init(m, gain=np.sqrt(2.0))

        # Global-state FiLM conditioning (initialized near identity)
        self.global_film = nn.Sequential(
            nn.Linear(self.global_dim, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, 2 * self.d_model),
        )
        _ortho_init(self.global_film[0], gain=np.sqrt(2.0))
        _ortho_init(self.global_film[2], gain=0.05)

        self.blocks = nn.ModuleList(
            [_SetAttentionBlock(self.d_model, self.n_heads, ffn_mult=self.ffn_mult) for _ in range(self.n_layers)]
        )
        self.ln_out = nn.LayerNorm(self.d_model)

        self.actor_head = nn.Sequential(
            nn.Linear(self.d_model + self.feat_dim, self.d_model),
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
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "n_layers": self.n_layers,
            "ffn_mult": self.ffn_mult,
        }

    def forward(
        self,
        candidate_features: torch.Tensor,
        global_state: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute masked pointer logits `(B, N)` and scalar values `(B,)`."""
        h = self.token_encoder(candidate_features)  # (B, N, D)
        film = self.global_film(global_state)  # (B, 2D)
        gamma, beta = torch.chunk(film, 2, dim=-1)
        h = h * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)

        for block in self.blocks:
            h = block(h)
        h = self.ln_out(h)

        actor_in = torch.cat([h, candidate_features], dim=-1)
        raw_logits = self.actor_head(actor_in).squeeze(-1)  # (B, N)
        mask_bool = action_mask.to(dtype=torch.bool)
        masked_logits = raw_logits.masked_fill(~mask_bool, -1e9)

        uncap_mean, uncap_max = _masked_mean_max(h, mask_bool)
        cap_mean, cap_max = _masked_mean_max(h, ~mask_bool)
        val_in = torch.cat([uncap_mean, uncap_max, cap_mean, cap_max, global_state], dim=-1)
        value = self.value_head(val_in).squeeze(-1)  # (B,)
        return masked_logits, value

    def get_action_and_value(
        self,
        candidate_features: torch.Tensor,
        global_state: torch.Tensor,
        action_mask: torch.Tensor,
        *,
        action: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample (or evaluate) masked action along with log_prob, entropy, and value."""
        masked_logits, value = self.forward(candidate_features, global_state, action_mask)
        dist = Categorical(logits=masked_logits)
        if action is None:
            action = torch.argmax(masked_logits, dim=-1) if deterministic else dist.sample()
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        return action, log_prob, entropy, value


@dataclass
class PPOConfig:
    """Hyperparameters for `AttentionPPOTrainer`."""

    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    ffn_mult: int = 2
    lr: float = 2e-3
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    vf_clip_coef: float = 0.2
    ent_coef: float = 0.001
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    n_steps: int = 240
    batch_size: int = 60
    n_epochs: int = 6
    seed: int = 0
    device: str = "cpu"
    anneal_lr: bool = True


def _adapt_candidate_features(
    feats: np.ndarray,
    expected_dim: int,
) -> np.ndarray:
    """Adapt `(N, F)` features to `(N, expected_dim)` by slicing or zero-padding."""
    arr = np.asarray(feats, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D candidate_features (N, F), got shape {arr.shape}.")
    f_in = arr.shape[1]
    if f_in == expected_dim:
        return arr
    if f_in > expected_dim:
        return arr[:, :expected_dim].copy()
    pad = np.zeros((arr.shape[0], expected_dim - f_in), dtype=np.float32)
    return np.concatenate([arr, pad], axis=1)


def _adapt_global_state(
    global_state: np.ndarray,
    expected_dim: int,
) -> np.ndarray:
    arr = np.asarray(global_state, dtype=np.float32).reshape(-1)
    g_in = arr.shape[0]
    if g_in == expected_dim:
        return arr
    if g_in > expected_dim:
        return arr[:expected_dim].copy()
    pad = np.zeros(expected_dim - g_in, dtype=np.float32)
    return np.concatenate([arr, pad], axis=0)


class AttentionPointerPolicy:
    """Inference wrapper implementing `BasePolicy` for a trained `AttentionPointerNet`."""

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        *,
        model: AttentionPointerNet | None = None,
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
            arch = payload["arch"]
            self.model = AttentionPointerNet(**arch).to(self.device)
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
            self.name = f"attention:{self.checkpoint_path.stem}"
        else:
            self.name = "attention"

    @classmethod
    def from_model(
        cls,
        model: AttentionPointerNet,
        *,
        deterministic: bool = True,
        device: str = "cpu",
        name: str = "attention",
    ) -> AttentionPointerPolicy:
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

        cand = _adapt_candidate_features(obs["candidate_features"], self.model.feat_dim)
        glob = _adapt_global_state(obs["global_state"], self.model.global_dim)

        cand_t = torch.from_numpy(cand).unsqueeze(0).to(self.device)
        glob_t = torch.from_numpy(glob).unsqueeze(0).to(self.device)
        mask_t = torch.from_numpy(mask).unsqueeze(0).to(self.device)

        logits, value = self.model(cand_t, glob_t, mask_t)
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
                f"AttentionPointerPolicy selected masked action {chosen}; "
                f"valid count={int(mask.sum())}."
            )
        return chosen


class AttentionPPOTrainer:
    """Self-contained PyTorch PPO trainer for `AttentionPointerNet`."""

    def __init__(
        self,
        feat_dim: int = CANDIDATE_FEATURE_DIM,
        global_dim: int = GLOBAL_STATE_DIM,
        config: PPOConfig | None = None,
    ) -> None:
        self.config = config or PPOConfig()
        self.device = torch.device(self.config.device)

        torch.manual_seed(self.config.seed)
        np.random.seed(self.config.seed)

        self.model = AttentionPointerNet(
            feat_dim=feat_dim,
            global_dim=global_dim,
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
            delta = float(rewards[t]) + self.config.gamma * next_val * next_non_terminal - float(values[t])
            last_gae = delta + self.config.gamma * self.config.gae_lambda * next_non_terminal * last_gae
            advantages[t] = last_gae
        returns = advantages + values
        return advantages, returns

    def _ppo_update(
        self,
        cand_buf: np.ndarray,
        glob_buf: np.ndarray,
        mask_buf: np.ndarray,
        act_buf: np.ndarray,
        logp_buf: np.ndarray,
        val_buf: np.ndarray,
        adv_buf: np.ndarray,
        ret_buf: np.ndarray,
        *,
        n_epochs: int,
        batch_size: int,
        ent_coef: float,
    ) -> dict[str, float]:
        self.model.train()
        n_samples = len(act_buf)
        effective_bs = max(1, min(int(batch_size), n_samples))

        b_cand = torch.from_numpy(cand_buf).to(self.device)
        b_glob = torch.from_numpy(glob_buf).to(self.device)
        b_mask = torch.from_numpy(mask_buf).to(self.device)
        b_act = torch.from_numpy(act_buf).to(self.device)
        b_logp = torch.from_numpy(logp_buf).to(self.device)
        b_val = torch.from_numpy(val_buf).to(self.device)
        b_adv = torch.from_numpy(adv_buf).to(self.device)
        b_ret = torch.from_numpy(ret_buf).to(self.device)

        if n_samples > 1:
            b_adv = (b_adv - b_adv.mean()) / (b_adv.std(unbiased=False) + 1e-8)

        pg_losses: list[float] = []
        v_losses: list[float] = []
        entropies: list[float] = []
        approx_kls: list[float] = []

        rng = np.random.default_rng(self.config.seed + self._episode_counter)
        for _ in range(n_epochs):
            inds = rng.permutation(n_samples)
            for start in range(0, n_samples, effective_bs):
                mb = inds[start : start + effective_bs]
                _, new_logp, entropy, new_val = self.model.get_action_and_value(
                    b_cand[mb],
                    b_glob[mb],
                    b_mask[mb],
                    action=b_act[mb],
                )
                log_ratio = new_logp - b_logp[mb]
                ratio = torch.exp(log_ratio)

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                    approx_kls.append(float(approx_kl))

                mb_adv = b_adv[mb]
                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(
                    ratio, 1.0 - self.config.clip_coef, 1.0 + self.config.clip_coef
                )
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Clipped value loss
                v_clipped = b_val[mb] + torch.clamp(
                    new_val - b_val[mb],
                    -self.config.vf_clip_coef,
                    self.config.vf_clip_coef,
                )
                v_loss_unclipped = (new_val - b_ret[mb]) ** 2
                v_loss_clipped = (v_clipped - b_ret[mb]) ** 2
                v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()

                ent_loss = entropy.mean()
                loss = pg_loss - ent_coef * ent_loss + self.config.vf_coef * v_loss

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

    def train(
        self,
        env: Any,
        total_timesteps: int,
        *,
        log_interval: int = 0,
    ) -> list[dict[str, float]]:
        """Train `AttentionPointerNet` with PPO on `env` for `total_timesteps` steps."""
        cfg = self.config
        n_steps = max(1, min(cfg.n_steps, int(total_timesteps)))
        num_updates = max(1, int(total_timesteps) // n_steps)

        obs, _ = env.reset(seed=cfg.seed)
        self._episode_counter += 1
        ep_reward = 0.0
        recent_ep_rewards: list[float] = []
        recent_ep_psnrs: list[float] = []
        history: list[dict[str, float]] = []

        for update in range(1, num_updates + 1):
            if cfg.anneal_lr:
                frac = 1.0 - (update - 1.0) / float(max(num_updates, 1))
                lr_now = max(cfg.lr * 0.1, frac * cfg.lr)
                for pg in self.optimizer.param_groups:
                    pg["lr"] = lr_now

            cand_list: list[np.ndarray] = []
            glob_list: list[np.ndarray] = []
            mask_list: list[np.ndarray] = []
            act_list: list[int] = []
            logp_list: list[float] = []
            val_list: list[float] = []
            rew_list: list[float] = []
            done_list: list[float] = []

            self.model.eval()
            for _ in range(n_steps):
                mask = np.asarray(env.action_masks(), dtype=bool)
                cand = _adapt_candidate_features(obs["candidate_features"], self.model.feat_dim)
                glob = _adapt_global_state(obs["global_state"], self.model.global_dim)

                with torch.no_grad():
                    cand_t = torch.from_numpy(cand).unsqueeze(0).to(self.device)
                    glob_t = torch.from_numpy(glob).unsqueeze(0).to(self.device)
                    mask_t = torch.from_numpy(mask).unsqueeze(0).to(self.device)
                    act_t, logp_t, _, val_t = self.model.get_action_and_value(
                        cand_t, glob_t, mask_t, deterministic=False
                    )

                act_int = int(act_t.item())
                next_obs, reward, terminated, truncated, info = env.step(act_int)
                done = bool(terminated or truncated)

                cand_list.append(cand)
                glob_list.append(glob)
                mask_list.append(mask)
                act_list.append(act_int)
                logp_list.append(float(logp_t.item()))
                val_list.append(float(val_t.item()))
                rew_list.append(float(reward))
                done_list.append(1.0 if done else 0.0)

                ep_reward += float(reward)
                if done:
                    recent_ep_rewards.append(ep_reward)
                    if "psnr" in info:
                        recent_ep_psnrs.append(float(info["psnr"]))
                    ep_reward = 0.0
                    obs, _ = env.reset(seed=cfg.seed + self._episode_counter)
                    self._episode_counter += 1
                else:
                    obs = next_obs

            # Bootstrap final value
            with torch.no_grad():
                mask = np.asarray(env.action_masks(), dtype=bool)
                cand = _adapt_candidate_features(obs["candidate_features"], self.model.feat_dim)
                glob = _adapt_global_state(obs["global_state"], self.model.global_dim)
                _, next_val_t = self.model(
                    torch.from_numpy(cand).unsqueeze(0).to(self.device),
                    torch.from_numpy(glob).unsqueeze(0).to(self.device),
                    torch.from_numpy(mask).unsqueeze(0).to(self.device),
                )
                next_val = float(next_val_t.item())

            rewards_arr = np.asarray(rew_list, dtype=np.float32)
            values_arr = np.asarray(val_list, dtype=np.float32)
            dones_arr = np.asarray(done_list, dtype=np.float32)
            adv_arr, ret_arr = self._compute_gae(rewards_arr, values_arr, dones_arr, next_val)

            stats = self._ppo_update(
                np.stack(cand_list, axis=0),
                np.stack(glob_list, axis=0),
                np.stack(mask_list, axis=0),
                np.asarray(act_list, dtype=np.int64),
                np.asarray(logp_list, dtype=np.float32),
                values_arr,
                adv_arr,
                ret_arr,
                n_epochs=cfg.n_epochs,
                batch_size=cfg.batch_size,
                ent_coef=cfg.ent_coef,
            )
            stats["update"] = float(update)
            stats["timesteps"] = float(update * n_steps)
            stats["mean_ep_reward"] = (
                float(np.mean(recent_ep_rewards[-10:])) if recent_ep_rewards else 0.0
            )
            stats["mean_ep_psnr"] = (
                float(np.mean(recent_ep_psnrs[-10:])) if recent_ep_psnrs else 0.0
            )
            history.append(stats)

            if log_interval > 0 and (update % log_interval == 0 or update == num_updates):
                print(
                    f"[AttentionPPO] update {update:3d}/{num_updates} | "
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
        batch_size: int = 64,
        lr: float = 1e-3,
        seed_offset: int = 5000,
    ) -> dict[str, float]:
        """Warm-start actor & critic via behavior cloning on an expert policy."""
        if n_episodes <= 0:
            return {"bc_loss": 0.0, "bc_acc": 0.0, "mean_ep_psnr": 0.0}

        cand_list: list[np.ndarray] = []
        glob_list: list[np.ndarray] = []
        mask_list: list[np.ndarray] = []
        act_list: list[int] = []
        ret_list: list[float] = []
        ep_psnrs: list[float] = []

        for ep in range(int(n_episodes)):
            ep_seed = self.config.seed + seed_offset + ep
            obs, _ = env.reset(seed=ep_seed)
            expert_policy.reset(seed=ep_seed)
            done = False
            ep_rews: list[float] = []
            info: dict[str, Any] = {}

            while not done:
                mask = np.asarray(env.action_masks(), dtype=bool)
                cand = _adapt_candidate_features(obs["candidate_features"], self.model.feat_dim)
                glob = _adapt_global_state(obs["global_state"], self.model.global_dim)
                act = int(expert_policy.select_action(obs, mask))
                obs, reward, terminated, truncated, info = env.step(act)
                done = bool(terminated or truncated)

                cand_list.append(cand)
                glob_list.append(glob)
                mask_list.append(mask)
                act_list.append(act)
                ep_rews.append(float(reward))

            # Compute discounted returns-to-go to warm-start the critic too.
            running = 0.0
            ep_rets = [0.0] * len(ep_rews)
            for t in reversed(range(len(ep_rews))):
                running = ep_rews[t] + self.config.gamma * running
                ep_rets[t] = running
            ret_list.extend(ep_rets)
            ep_psnrs.append(float(info.get("psnr", 0.0)))

        b_cand = torch.from_numpy(np.stack(cand_list, axis=0)).to(self.device)
        b_glob = torch.from_numpy(np.stack(glob_list, axis=0)).to(self.device)
        b_mask = torch.from_numpy(np.stack(mask_list, axis=0)).to(self.device)
        b_act = torch.from_numpy(np.asarray(act_list, dtype=np.int64)).to(self.device)
        b_ret = torch.from_numpy(np.asarray(ret_list, dtype=np.float32)).to(self.device)

        n_samples = len(act_list)
        effective_bs = max(1, min(int(batch_size), n_samples))
        old_lrs = [pg["lr"] for pg in self.optimizer.param_groups]
        for pg in self.optimizer.param_groups:
            pg["lr"] = float(lr)

        rng = np.random.default_rng(self.config.seed + seed_offset)
        final_loss = 0.0
        final_acc = 0.0
        try:
            self.model.train()
            for _ in range(int(n_epochs)):
                inds = rng.permutation(n_samples)
                epoch_losses: list[float] = []
                epoch_accs: list[float] = []
                for start in range(0, n_samples, effective_bs):
                    mb = inds[start : start + effective_bs]
                    logits, values = self.model(b_cand[mb], b_glob[mb], b_mask[mb])
                    ce_loss = nn.functional.cross_entropy(logits, b_act[mb])
                    v_loss = 0.5 * nn.functional.mse_loss(values, b_ret[mb])
                    loss = ce_loss + 0.1 * v_loss

                    self.optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
                    self.optimizer.step()

                    with torch.no_grad():
                        preds = torch.argmax(logits, dim=-1)
                        acc = (preds == b_act[mb]).float().mean().item()
                    epoch_losses.append(float(ce_loss.item()))
                    epoch_accs.append(float(acc))
                final_loss = float(np.mean(epoch_losses))
                final_acc = float(np.mean(epoch_accs))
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
        """Stage-2 fine-tuning loop (e.g. directly on real GPU `perf-gs` rewards)."""
        if n_episodes <= 0:
            return []

        old_lrs = [pg["lr"] for pg in self.optimizer.param_groups]
        if lr is not None:
            for pg in self.optimizer.param_groups:
                pg["lr"] = float(lr)

        use_ent = self.config.ent_coef * 0.5 if ent_coef is None else float(ent_coef)
        use_bs = self.config.batch_size if batch_size is None else int(batch_size)
        chunk_size = max(1, min(int(update_every_episodes), int(n_episodes)))

        history: list[dict[str, float]] = []
        cand_list: list[np.ndarray] = []
        glob_list: list[np.ndarray] = []
        mask_list: list[np.ndarray] = []
        act_list: list[int] = []
        logp_list: list[float] = []
        val_list: list[float] = []
        rew_list: list[float] = []
        done_list: list[float] = []
        chunk_rewards: list[float] = []
        chunk_psnrs: list[float] = []

        try:
            for ep in range(int(n_episodes)):
                obs, _ = env.reset(seed=self.config.seed + seed_offset + ep)
                self._episode_counter += 1
                done = False
                ep_rew = 0.0
                info: dict[str, Any] = {}

                self.model.eval()
                while not done:
                    mask = np.asarray(env.action_masks(), dtype=bool)
                    cand = _adapt_candidate_features(obs["candidate_features"], self.model.feat_dim)
                    glob = _adapt_global_state(obs["global_state"], self.model.global_dim)

                    with torch.no_grad():
                        cand_t = torch.from_numpy(cand).unsqueeze(0).to(self.device)
                        glob_t = torch.from_numpy(glob).unsqueeze(0).to(self.device)
                        mask_t = torch.from_numpy(mask).unsqueeze(0).to(self.device)
                        act_t, logp_t, _, val_t = self.model.get_action_and_value(
                            cand_t, glob_t, mask_t, deterministic=False
                        )

                    act_int = int(act_t.item())
                    obs, reward, terminated, truncated, info = env.step(act_int)
                    done = bool(terminated or truncated)

                    cand_list.append(cand)
                    glob_list.append(glob)
                    mask_list.append(mask)
                    act_list.append(act_int)
                    logp_list.append(float(logp_t.item()))
                    val_list.append(float(val_t.item()))
                    rew_list.append(float(reward))
                    done_list.append(1.0 if done else 0.0)
                    ep_rew += float(reward)

                chunk_rewards.append(ep_rew)
                chunk_psnrs.append(float(info.get("psnr", 0.0)))

                if (ep + 1) % chunk_size == 0 or (ep + 1) == n_episodes:
                    rewards_arr = np.asarray(rew_list, dtype=np.float32)
                    values_arr = np.asarray(val_list, dtype=np.float32)
                    dones_arr = np.asarray(done_list, dtype=np.float32)
                    adv_arr, ret_arr = self._compute_gae(rewards_arr, values_arr, dones_arr, 0.0)
                    stats = self._ppo_update(
                        np.stack(cand_list, axis=0),
                        np.stack(glob_list, axis=0),
                        np.stack(mask_list, axis=0),
                        np.asarray(act_list, dtype=np.int64),
                        np.asarray(logp_list, dtype=np.float32),
                        values_arr,
                        adv_arr,
                        ret_arr,
                        n_epochs=n_epochs,
                        batch_size=use_bs,
                        ent_coef=use_ent,
                    )
                    stats["episode"] = float(ep + 1)
                    stats["mean_ep_reward"] = float(np.mean(chunk_rewards))
                    stats["mean_ep_psnr"] = float(np.mean(chunk_psnrs))
                    history.append(stats)

                    cand_list.clear()
                    glob_list.clear()
                    mask_list.clear()
                    act_list.clear()
                    logp_list.clear()
                    val_list.clear()
                    rew_list.clear()
                    done_list.clear()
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
        payload = {
            "format_version": 1,
            "arch": self.model.arch_config(),
            "config": asdict(self.config),
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "metadata": dict(metadata or {}),
        }
        torch.save(payload, out_path)
        return out_path

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        device: str = "cpu",
    ) -> AttentionPPOTrainer:
        payload = torch.load(Path(path), map_location=device, weights_only=False)
        cfg_dict = dict(payload.get("config") or {})
        cfg_dict["device"] = device
        config = PPOConfig(**cfg_dict)
        arch = payload["arch"]
        trainer = cls(
            feat_dim=int(arch["feat_dim"]),
            global_dim=int(arch["global_dim"]),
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
    ) -> AttentionPointerPolicy:
        return AttentionPointerPolicy.from_model(
            self.model,
            deterministic=deterministic,
            device=str(self.device),
            name=name or "attention",
        )
