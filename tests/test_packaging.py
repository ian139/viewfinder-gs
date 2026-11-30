"""Packaging tests: Gymnasium registration, CLI entry points, and clean runpy invocation."""

from __future__ import annotations

import shutil
import subprocess
import sys
from importlib.metadata import entry_points

import gymnasium as gym
import numpy as np

import viewfinder_gs
from tests.conftest import make_synthetic_scene
from viewfinder_gs.core import VISUAL_STAT_DIM
from viewfinder_gs.env import CANDIDATE_FEATURE_DIM, CANDIDATE_FEATURE_DIM_RECON


def test_gym_make_viewfinder_v0_and_visual_v0() -> None:
    """`import viewfinder_gs` registers Viewfinder-v0 and ViewfinderVisual-v0 idempotently."""
    assert "Viewfinder-v0" in gym.envs.registry
    assert "ViewfinderVisual-v0" in gym.envs.registry

    # Calling internal registration a second time must be a no-op
    viewfinder_gs._register_envs()

    scene = make_synthetic_scene(name="pkg_test", n_cameras=32, seed=4)

    env = gym.make("Viewfinder-v0", scene=scene, backend="mock", budget=4)
    try:
        obs, _ = env.reset(seed=0)
        assert env.observation_space.contains(obs)
        assert obs["candidate_features"].shape == (scene.n_candidates, CANDIDATE_FEATURE_DIM)
        assert set(obs.keys()) == {"candidate_features", "global_state", "action_mask"}
        act = int(np.flatnonzero(obs["action_mask"])[0])
        obs2, reward, terminated, truncated, _ = env.step(act)
        assert env.observation_space.contains(obs2)
        assert isinstance(reward, float)
        assert not terminated and not truncated
    finally:
        env.close()

    env_vis = gym.make(
        "ViewfinderVisual-v0",
        scene=scene,
        backend="mock",
        budget=4,
        visual_probe_k=6,
    )
    try:
        obs_v, _ = env_vis.reset(seed=0)
        assert env_vis.observation_space.contains(obs_v)
        assert obs_v["candidate_features"].shape == (scene.n_candidates, CANDIDATE_FEATURE_DIM_RECON)
        assert obs_v["probe_images"].shape == (6, 3, 36, 64)
        assert obs_v["probe_stats"].shape == (scene.n_candidates, VISUAL_STAT_DIM)
    finally:
        env_vis.close()


def test_cli_entry_points_registered_and_runnable() -> None:
    """Console scripts viewfinder-ui and viewfinder-arena are installed and print --help cleanly."""
    eps = {ep.name: ep.value for ep in entry_points(group="console_scripts")}
    assert eps.get("viewfinder-ui") == "viewfinder_gs.bridge.server:main"
    assert eps.get("viewfinder-arena") == "viewfinder_gs.arena.cli:main"

    for script_name in ("viewfinder-ui", "viewfinder-arena"):
        exe = shutil.which(script_name)
        if exe is None:
            # Fall back to sibling of sys.executable (e.g. .venv/bin/<script>)
            candidate = sys.executable.rsplit("/", 1)[0] + "/" + script_name
            exe = candidate
        proc = subprocess.run(
            [exe, "--help"],
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
        assert proc.returncode == 0, f"{script_name} --help failed: {proc.stderr}"
        assert "usage:" in proc.stdout.lower()


def test_bridge_server_module_zero_runpy_runtime_warning() -> None:
    """`python -m viewfinder_gs.bridge.server --help` emits zero RuntimeWarning."""
    proc = subprocess.run(
        [sys.executable, "-W", "error::RuntimeWarning", "-m", "viewfinder_gs.bridge.server", "--help"],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert proc.returncode == 0, (
        f"Unexpected error/RuntimeWarning:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert "RuntimeWarning" not in proc.stderr
    assert "usage:" in proc.stdout.lower()

    # Existing package-level lazy exports still work
    from viewfinder_gs.bridge import (
        LiveCoachHTTPServer,
        LiveCoachSession,
        create_server,
    )

    assert callable(create_server)
    assert LiveCoachHTTPServer is not None
    assert LiveCoachSession is not None
