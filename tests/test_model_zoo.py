"""Tests for the auto-discovered Model Zoo registry, Bridge API, and Arena CLI."""

from __future__ import annotations

import io
import json
import threading
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image

from viewfinder_gs.arena.cli import build_parser as build_arena_parser
from viewfinder_gs.arena.cli import main as arena_cli_main
from viewfinder_gs.bridge import CameraPose, LiveAdapter, create_server
from viewfinder_gs.bridge.server import build_parser as build_server_parser
from viewfinder_gs.env.attention_policy import AttentionPPOTrainer
from viewfinder_gs.env.registry import ModelEntry, discover_models, inspect_checkpoint

TRUCK_SCENE = Path(__file__).resolve().parent.parent / "datasets" / "tandt" / "truck"


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    timeout: float = 20.0,
) -> tuple[int, dict[str, Any]]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def _save_dummy_attention_ckpt(path: Path, *, travel_cost: float = 0.0) -> Path:
    trainer = AttentionPPOTrainer(feat_dim=10, global_dim=6)
    return trainer.save(
        path,
        metadata={
            "train_scenes": ["truck", "playroom"],
            "travel_cost": travel_cost,
            "init_mode": "random_cloud",
        },
    )


def _save_dummy_visual_ckpt(path: Path, *, travel_cost: float = 0.25) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 2,
        "arch": "visual_pointer",
        "arch_config": {
            "feat_dim": 14,
            "global_dim": 6,
            "d_model": 64,
            "d_vis": 32,
            "n_heads": 4,
            "n_layers": 2,
        },
        "config": {"lr": 1e-3, "seed": 0},
        "model_state_dict": {"unprobed_vis_embed": torch.zeros(32)},
        "metadata": {
            "arch": "visual_pointer",
            "train_scenes": ["truck", "playroom", "drjohnson"],
            "travel_cost": travel_cost,
            "init_mode": "random_cloud",
            "include_recon_features": True,
            "include_visual_probes": True,
            "visual_probe_k": 12,
            "visual_probe_size": [36, 64],
        },
    }
    torch.save(payload, path)
    return path


def _save_dummy_zip_ckpt(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("data", b"{}")
    return path


# ---------------------------------------------------------------------------
# 1. Registry: inspect_checkpoint & discover_models
# ---------------------------------------------------------------------------


def test_inspect_and_discover_models_across_architectures(tmp_path: Path) -> None:
    attn_path = _save_dummy_attention_ckpt(tmp_path / "attention_ppo_multiscene.pt")
    vis_path = _save_dummy_visual_ckpt(tmp_path / "visual_ppo_travel.pt", travel_cost=0.25)
    zip_path = _save_dummy_zip_ckpt(tmp_path / "ppo_truck_baseline.zip")

    # Corrupted files that must be skipped gracefully with warnings
    bad_pt = tmp_path / "corrupted_model.pt"
    bad_pt.write_bytes(b"not a valid torch checkpoint")
    bad_zip = tmp_path / "corrupted_sb3.zip"
    bad_zip.write_bytes(b"not a valid zip file")
    # Unrelated file that must be ignored silently
    (tmp_path / "notes.txt").write_text("ignore me", encoding="utf-8")

    # Direct inspect_checkpoint checks
    attn_entry = inspect_checkpoint(attn_path)
    assert isinstance(attn_entry, ModelEntry)
    assert attn_entry.alias == "attention_ppo_multiscene"
    assert attn_entry.arch == "attention_pointer"
    assert attn_entry.spec == f"attention:{attn_path}"
    assert attn_entry.label == "Attention PPO (multiscene)"
    assert attn_entry.metadata["train_scenes"] == ["truck", "playroom"]
    assert attn_entry.metadata["init_mode"] == "random_cloud"
    assert attn_entry.metadata["travel_cost"] == pytest.approx(0.0)

    vis_entry = inspect_checkpoint(vis_path)
    assert vis_entry.alias == "visual_ppo_travel"
    assert vis_entry.arch == "visual_pointer"
    assert vis_entry.spec == f"visual:{vis_path}"
    assert vis_entry.label == "Visual PPO (travel)"
    assert vis_entry.metadata["train_scenes"] == ["truck", "playroom", "drjohnson"]
    assert vis_entry.metadata["travel_cost"] == pytest.approx(0.25)
    assert vis_entry.metadata["visual_probe_k"] == 12

    zip_entry = inspect_checkpoint(zip_path)
    assert zip_entry.alias == "ppo_truck_baseline"
    assert zip_entry.arch == "maskable_ppo"
    assert zip_entry.spec == f"ppo:{zip_path}"
    assert zip_entry.label == "Maskable PPO (truck baseline)"

    # Directory discovery skips corrupted files with warnings and sorts deterministically
    with pytest.warns(UserWarning, match="Skipping unreadable checkpoint"):
        entries = discover_models(tmp_path)

    assert [e.alias for e in entries] == [
        "attention_ppo_multiscene",
        "ppo_truck_baseline",
        "visual_ppo_travel",
    ]
    # All entries serialize cleanly to JSON
    serialized = json.dumps([e.to_dict() for e in entries])
    assert "visual_pointer" in serialized
    assert "attention_pointer" in serialized

    # Missing directory returns empty list cleanly
    assert discover_models(tmp_path / "does_not_exist") == []


def test_discover_models_disambiguates_nested_aliases(tmp_path: Path) -> None:
    _save_dummy_attention_ckpt(tmp_path / "a" / "policy.pt")
    _save_dummy_attention_ckpt(tmp_path / "b" / "policy.pt")

    entries = discover_models(tmp_path, recursive=True)
    assert len(entries) == 2
    assert len({e.alias for e in entries}) == 2


# ---------------------------------------------------------------------------
# 2. Bridge Server: --models-dir, /api/models, /api/models/refresh, neutral PNG
# ---------------------------------------------------------------------------


def test_bridge_server_models_dir_and_live_refresh(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    ckpt1 = _save_dummy_attention_ckpt(models_dir / "attention_ppo_alpha.pt")

    # CLI parser accepts --models-dir
    parser = build_server_parser()
    parsed = parser.parse_args(["--models-dir", str(models_dir)])
    assert parsed.models_dir == str(models_dir)

    server = create_server(
        host="127.0.0.1",
        port=0,
        policy_spec="coverage",
        models_dir=models_dir,
        budget=4,
        seed=0,
        num_candidates=16,
    )
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        # GET /api/models lists initially discovered checkpoint
        status, models_data = _http_json(f"{base_url}/api/models")
        assert status == 200
        assert models_data["count"] == 1
        assert models_data["models"][0]["alias"] == "attention_ppo_alpha"
        assert models_data["models"][0]["spec"] == f"attention:{ckpt1}"
        assert f"attention:{ckpt1}" in models_data["available_policies"]
        assert models_data["policy_labels"][f"attention:{ckpt1}"] == "Attention PPO (alpha)"

        # Switch to discovered model using its alias directly
        status, switched = _http_json(
            f"{base_url}/api/policy",
            method="POST",
            payload={"policy": "attention_ppo_alpha", "reset": False},
        )
        assert status == 200
        assert switched["policy_spec"] == f"attention:{ckpt1}"
        assert switched["recommendation"] is not None

        # Drop a second checkpoint into models_dir while server is running
        ckpt2 = _save_dummy_attention_ckpt(models_dir / "attention_ppo_beta.pt", travel_cost=0.1)

        # POST /api/models/refresh picks it up live without restarting
        status, refreshed = _http_json(
            f"{base_url}/api/models/refresh",
            method="POST",
            payload={},
        )
        assert status == 200
        assert refreshed["count"] == 2
        aliases = [m["alias"] for m in refreshed["models"]]
        assert aliases == ["attention_ppo_alpha", "attention_ppo_beta"]
        assert f"attention:{ckpt2}" in refreshed["available_policies"]

        # State endpoint also reflects the newly refreshed model
        status, state = _http_json(f"{base_url}/api/state")
        assert status == 200
        assert f"attention:{ckpt2}" in state["available_policies"]
        assert state["policy_labels"][f"attention:{ckpt2}"] == "Attention PPO (beta)"

        # Synthetic preview PNG uses the clean neutral minimal canvas (no dark navy banner)
        with urllib.request.urlopen(f"{base_url}/api/render/witness.png", timeout=10.0) as resp:
            assert resp.status == 200
            img = Image.open(io.BytesIO(resp.read()))
            img.load()
            top_left = img.getpixel((2, 2))
            assert top_left == (241, 241, 239)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)


# ---------------------------------------------------------------------------
# 3. LiveAdapter visual_probe forwarding
# ---------------------------------------------------------------------------


class _VisualProbeCapturePolicy:
    """Stub policy that verifies `visual_probe` arrays reach `select_action`."""

    name = "visual_stub"
    uses_visual_probe = True

    def __init__(self) -> None:
        self.last_obs_keys: set[str] = set()

    def reset(self, seed: int | None = None) -> None:
        del seed

    def select_action(self, obs: dict[str, np.ndarray], action_mask: np.ndarray) -> int:
        self.last_obs_keys = set(obs.keys())
        valid = np.flatnonzero(action_mask)
        return int(valid[0])


def test_live_adapter_forwards_visual_probe_to_policy() -> None:
    policy = _VisualProbeCapturePolicy()
    adapter = LiveAdapter(policy, num_candidates=12, budget=4)
    init_pose = CameraPose(
        position=adapter.candidate_positions[0].tolist(),
        forward=adapter.candidate_look_dirs[0].tolist(),
    )
    fake_probe = {
        "probe_indices": np.array([1, 2, -1, -1], dtype=np.int64),
        "probe_images": np.zeros((4, 3, 36, 64), dtype=np.float32),
        "probe_stats": np.zeros((12, 4), dtype=np.float32),
        "probe_mask": np.zeros((12,), dtype=bool),
    }
    inst = adapter.recommend_next_view(
        init_pose,
        [init_pose],
        captured_indices=[0],
        visual_probe=fake_probe,
    )
    assert inst is not None
    assert {"probe_indices", "probe_images", "probe_stats", "probe_mask"} <= policy.last_obs_keys


# ---------------------------------------------------------------------------
# 4. Arena CLI --models-dir integration
# ---------------------------------------------------------------------------


def test_arena_cli_parser_supports_models_dir() -> None:
    parser = build_arena_parser()
    args = parser.parse_args(["--scene", "datasets/tandt/truck", "--models-dir", "outputs/models"])
    assert args.models_dir == "outputs/models"


@pytest.mark.gpu
@pytest.mark.skipif(not TRUCK_SCENE.exists(), reason="datasets/tandt/truck not present")
def test_arena_cli_models_dir_runs_discovered_models(tmp_path: Path) -> None:
    models_dir = tmp_path / "zoo"
    _save_dummy_attention_ckpt(models_dir / "attention_ppo_zoo_test.pt")

    out_dir = tmp_path / "arena_zoo_out"
    rc = arena_cli_main(
        [
            "--scene",
            str(TRUCK_SCENE),
            "--policies",
            "coverage",
            "--models-dir",
            str(models_dir),
            "--budget",
            "4",
            "--seeds",
            "0",
            "--backend",
            "mock",
            "--downsample",
            "8",
            "--no-strips",
            "--out",
            str(out_dir),
        ]
    )
    assert rc == 0
    leaderboard = json.loads((out_dir / "leaderboard.json").read_text(encoding="utf-8"))
    policy_names = {row["policy_name"] for row in leaderboard["leaderboard"]}
    assert "coverage" in policy_names
    assert "attention:attention_ppo_zoo_test" in policy_names


# ---------------------------------------------------------------------------
# 5. Live VisualPointerPolicy + render_probe integration (runs when available)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.skipif(not TRUCK_SCENE.exists(), reason="datasets/tandt/truck not present")
def test_bridge_server_live_visual_policy_with_render_probe(tmp_path: Path) -> None:
    visual_mod = pytest.importorskip("viewfinder_gs.env.visual_policy")
    models_dir = tmp_path / "visual_zoo"
    ckpt_path = models_dir / "visual_ppo_smoke.pt"

    trainer = visual_mod.VisualPPOTrainer(feat_dim=14, global_dim=6)
    trainer.save(
        ckpt_path,
        metadata={
            "train_scenes": ["truck"],
            "travel_cost": 0.0,
            "init_mode": "random_cloud",
            "visual_probe_k": 4,
            "visual_probe_size": [36, 64],
        },
    )

    server = create_server(
        host="127.0.0.1",
        port=0,
        scene_path=TRUCK_SCENE,
        backend="mock",
        policy_spec="coverage",
        models_dir=models_dir,
        budget=4,
        seed=0,
        downsample=8,
        steps_per_view=5,
        init_steps=5,
    )
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        status, models_data = _http_json(f"{base_url}/api/models")
        assert status == 200
        assert models_data["count"] == 1
        assert models_data["models"][0]["arch"] == "visual_pointer"
        assert models_data["models"][0]["spec"] == f"visual:{ckpt_path}"

        # Switch to visual policy and step with live render probing
        status, switched = _http_json(
            f"{base_url}/api/policy",
            method="POST",
            payload={"policy": "visual_ppo_smoke", "reset": True},
        )
        assert status == 200
        assert switched["policy_spec"] == f"visual:{ckpt_path}"
        assert switched["recommendation"] is not None

        status, stepped = _http_json(f"{base_url}/api/step", method="POST", payload={})
        assert status == 200
        assert stepped["captured_count"] == 2
        assert stepped["recommendation"] is not None
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)
