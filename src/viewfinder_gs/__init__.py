"""Viewfinder-GS: Active View Planning RL sandbox, benchmark arena, and live capture coach."""

from __future__ import annotations

import gymnasium as gym

__version__ = "0.1.0"


def _register_envs() -> None:
    """Idempotently register Viewfinder Gymnasium environments."""
    if "Viewfinder-v0" not in gym.envs.registry:
        gym.register(
            id="Viewfinder-v0",
            entry_point="viewfinder_gs.env.viewfinder_env:ViewfinderEnv",
        )
    if "ViewfinderVisual-v0" not in gym.envs.registry:
        gym.register(
            id="ViewfinderVisual-v0",
            entry_point="viewfinder_gs.env.viewfinder_env:ViewfinderEnv",
            kwargs={
                "include_recon_features": True,
                "include_visual_probes": True,
            },
        )


_register_envs()

__all__ = ["__version__"]
