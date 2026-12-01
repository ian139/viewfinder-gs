"""Tests for Viewfinder-GS Live Coach Bridge v2 & Research HUD."""

from __future__ import annotations

import io
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from viewfinder_gs.bridge import CameraPose, LiveAdapter, create_server
from viewfinder_gs.bridge.server import build_parser
from viewfinder_gs.core import SceneBundle

TRUCK_SCENE = Path(__file__).resolve().parent.parent / "datasets" / "tandt" / "truck"


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    timeout: float = 30.0,
) -> tuple[int, dict[str, Any]]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def _http_png(url: str, *, timeout: float = 30.0) -> tuple[int, str, Image.Image]:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        ctype = resp.headers.get("Content-Type", "")
        raw = resp.read()
        img = Image.open(io.BytesIO(raw))
        img.load()
        return resp.status, ctype, img


# ---------------------------------------------------------------------------
# 1. Synthetic Ring HUD v2 endpoints: pointcloud, renders, live policy switch
# ---------------------------------------------------------------------------


def test_hud_v2_synthetic_ring_endpoints_and_policy_switching() -> None:
    server = create_server(
        host="127.0.0.1",
        port=0,
        policy_spec="coverage",
        budget=5,
        seed=0,
        num_candidates=20,
        travel_cost=0.25,
    )
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        # HTML HUD is self-contained and wires up the core UI elements
        with urllib.request.urlopen(f"{base_url}/", timeout=5.0) as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "<title>Viewfinder</title>" in html
            assert 'id="captureBtn"' in html
            assert 'id="policySelect"' in html
            assert "orbitCanvas" in html
            assert "sparkCanvas" in html
            assert "/api/pointcloud" in html
            assert "/api/render/witness.png" in html
            assert "/api/render/target.png" in html
            assert "reset: true" in html
            assert "https://cdn" not in html
            assert "unpkg.com" not in html
            assert "<link" not in html
            assert "<script src" not in html

        # GET /api/pointcloud
        status, pc = _http_json(f"{base_url}/api/pointcloud")
        assert status == 200
        assert 0 < pc["count"] <= 2500
        assert len(pc["points"]) == pc["count"]
        sample = np.asarray(pc["points"], dtype=np.float32)
        assert sample.shape == (pc["count"], 6)
        assert np.all(np.isfinite(sample))
        assert float(sample[:, 3:6].min()) >= 0.0
        assert float(sample[:, 3:6].max()) <= 1.0

        # GET /api/render/witness.png & /api/render/target.png
        for endpoint in ("/api/render/witness.png", "/api/render/target.png"):
            st, ctype, img = _http_png(f"{base_url}{endpoint}")
            assert st == 200
            assert "image/png" in ctype
            assert img.format == "PNG"
            assert img.mode == "RGB"
            assert img.size[0] > 64 and img.size[1] > 64
            arr = np.asarray(img, dtype=np.float32)
            assert float(arr.std()) > 1.0

        # State includes research telemetry fields
        status, state0 = _http_json(f"{base_url}/api/state")
        assert status == 200
        assert state0["backend"] == "mock"
        assert state0["travel_cost"] == pytest.approx(0.25)
        assert state0["psnr"] > 0.0
        assert 0.0 < state0["ssim"] <= 1.0
        assert state0["n_gaussians"] > 0
        assert state0["witness_camera"] is not None
        ver0 = state0["state_version"]

        # Live in-place policy switch via POST /api/policy (preserves captured_count)
        status, switched = _http_json(
            f"{base_url}/api/policy",
            method="POST",
            payload={"policy": "farthest", "reset": False},
        )
        assert status == 200
        assert switched["policy_spec"] == "farthest"
        assert switched["policy_name"] == "farthest"
        assert switched["captured_count"] == state0["captured_count"]
        assert switched["state_version"] > ver0

        # Step advances metrics and state_version
        status, state1 = _http_json(
            f"{base_url}/api/step",
            method="POST",
            payload={"mode": "follow_coach"},
        )
        assert status == 200
        assert state1["captured_count"] == 2
        assert state1["state_version"] > switched["state_version"]
        assert len(state1["history"]) == 2
        assert "psnr" in state1["history"][-1]
        assert "ssim" in state1["history"][-1]

        # Live policy switch with reset=True resets episode to shot 1
        status, reset_via_policy = _http_json(
            f"{base_url}/api/policy",
            method="POST",
            payload={"policy": "random", "reset": True},
        )
        assert status == 200
        assert reset_via_policy["policy_spec"] == "random"
        assert reset_via_policy["captured_count"] == 1

        # Missing policy field returns 400
        status, err = _http_json(f"{base_url}/api/policy", method="POST", payload={})
        assert status == 400
        assert "error" in err
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)


# ---------------------------------------------------------------------------
# 2. CLI parser supports all HUD v2 flags
# ---------------------------------------------------------------------------


def test_server_cli_parser_flags() -> None:
    parser = build_parser()
    defaults = parser.parse_args([])
    assert defaults.init_mode == "random_cloud"
    assert defaults.sh_degree == 1
    assert defaults.steps_per_view == 80
    assert defaults.init_steps == 80
    assert defaults.eval_subsample == 8

    args = parser.parse_args(
        [
            "--scene",
            "datasets/tandt/truck",
            "--backend",
            "perf-gs",
            "--init-mode",
            "colmap",
            "--sh-degree",
            "0",
            "--policy",
            "attention:outputs/model.pt",
            "--checkpoints",
            "outputs/a.pt",
            "ppo:outputs/b.zip",
            "--travel-cost",
            "0.25",
            "--budget",
            "12",
            "--downsample",
            "4",
            "--steps-per-view",
            "20",
        ]
    )
    assert args.scene == "datasets/tandt/truck"
    assert args.backend == "perf-gs"
    assert args.init_mode == "colmap"
    assert args.sh_degree == 0
    assert args.policy == "attention:outputs/model.pt"
    assert args.checkpoints == ["outputs/a.pt", "ppo:outputs/b.zip"]
    assert args.travel_cost == pytest.approx(0.25)
    assert args.budget == 12
    assert args.downsample == 4
    assert args.steps_per_view == 20


# ---------------------------------------------------------------------------
# 3. LiveAdapter automatic recon-feature padding & AttentionPointerPolicy
# ---------------------------------------------------------------------------


class _Dummy14DimPolicy:
    """Minimal BasePolicy stub requiring 14-dim candidate features."""

    name = "dummy14"
    feature_dim = 14

    def reset(self, seed: int | None = None) -> None:
        del seed

    def select_action(self, obs: dict[str, np.ndarray], action_mask: np.ndarray) -> int:
        feats = obs["candidate_features"]
        assert feats.shape[1] == 14
        valid = np.flatnonzero(action_mask)
        return int(valid[0])


def test_live_adapter_auto_pads_recon_features_for_14dim_policy() -> None:
    adapter = LiveAdapter(_Dummy14DimPolicy(), num_candidates=16, budget=4)
    init_pose = CameraPose(
        position=adapter.candidate_positions[0].tolist(),
        forward=adapter.candidate_look_dirs[0].tolist(),
    )
    obs, mask = adapter.build_observation(init_pose, [init_pose], captured_indices=[0])
    assert obs["candidate_features"].shape == (16, 14)
    assert int(mask.sum()) == 15

    inst = adapter.recommend_next_view(init_pose, [init_pose], captured_indices=[0])
    assert inst is not None
    assert inst.candidate_index != 0


def test_live_adapter_with_variable_n_attention_policy(tmp_path: Path) -> None:
    """Verify LiveAdapter + LiveCoachSession work seamlessly with AttentionPointerPolicy."""
    attention_mod = pytest.importorskip("viewfinder_gs.env.attention_policy")
    trainer = attention_mod.AttentionPPOTrainer(feat_dim=10, global_dim=6)
    ckpt_path = tmp_path / "attn_test.pt"
    trainer.save(ckpt_path)

    from viewfinder_gs.env.baselines import make_policy

    spec = f"attention:{ckpt_path}"
    policy = make_policy(spec, seed=0)

    # Variable-N test #1: synthetic ring N=24
    adapter_ring = LiveAdapter(policy, num_candidates=24, budget=5)
    init_pose = CameraPose(
        position=adapter_ring.candidate_positions[0].tolist(),
        forward=adapter_ring.candidate_look_dirs[0].tolist(),
    )
    inst = adapter_ring.recommend_next_view(init_pose, [init_pose], captured_indices=[0])
    assert inst is not None
    assert 0 <= inst.candidate_index < 24
    assert inst.candidate_index != 0

    # Variable-N test #2: COLMAP truck scene (N=219) if available
    if TRUCK_SCENE.exists():
        scene = SceneBundle.load(TRUCK_SCENE, downsample=8, load_images=False)
        adapter_scene = LiveAdapter.from_scene(policy, scene, budget=5)
        init_scene_pose = CameraPose(
            position=adapter_scene.candidate_positions[0].tolist(),
            forward=adapter_scene.candidate_look_dirs[0].tolist(),
        )
        inst2 = adapter_scene.recommend_next_view(
            init_scene_pose, [init_scene_pose], captured_indices=[0]
        )
        assert inst2 is not None
        assert 0 <= inst2.candidate_index < scene.n_candidates
        assert inst2.candidate_index != 0

    # Checkpoint registered in LiveCoachSession policy switcher
    server = create_server(
        host="127.0.0.1",
        port=0,
        policy_spec="coverage",
        checkpoints=[str(ckpt_path)],
        budget=4,
        num_candidates=18,
    )
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        status, state = _http_json(f"{base_url}/api/state")
        assert status == 200
        assert spec in state["available_policies"]

        status, switched = _http_json(
            f"{base_url}/api/policy",
            method="POST",
            payload={"policy": spec, "reset": False},
        )
        assert status == 200
        assert switched["policy_spec"] == spec
        assert switched["recommendation"] is not None
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)


# ---------------------------------------------------------------------------
# 4. Real GPU perf-gs backend 2-step smoke test on datasets/tandt/truck
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.skipif(not TRUCK_SCENE.exists(), reason="datasets/tandt/truck not present")
def test_hud_v2_real_perfgs_backend_smoke() -> None:
    server = create_server(
        host="127.0.0.1",
        port=0,
        scene_path=TRUCK_SCENE,
        backend="perf-gs",
        policy_spec="coverage",
        budget=4,
        seed=0,
        downsample=4,
        steps_per_view=15,
        init_steps=15,
        max_splats=200_000,
        eval_subsample=4,
    )
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        # Initial state backed by real IncrementalGSTrainer
        status, state0 = _http_json(f"{base_url}/api/state")
        assert status == 200
        assert state0["backend"] == "perf-gs"
        assert state0["has_scene"] is True
        assert state0["scene_name"] == "truck"
        assert state0["psnr"] > 5.0
        assert 0.0 < state0["ssim"] <= 1.0
        assert state0["n_gaussians"] > 1000
        assert state0["witness_camera"]["cam_idx"] >= 0

        # Real COLMAP point cloud subsampled <= 2500
        status, pc = _http_json(f"{base_url}/api/pointcloud")
        assert status == 200
        assert 200 <= pc["count"] <= 2500

        # Real 3DGS witness & target PNG renders
        st_w, ctype_w, img_w = _http_png(f"{base_url}/api/render/witness.png")
        assert st_w == 200 and "image/png" in ctype_w
        assert img_w.size[0] > 100 and img_w.size[1] > 100
        assert float(np.asarray(img_w, dtype=np.float32).std()) > 2.0

        st_t, ctype_t, img_t = _http_png(f"{base_url}/api/render/target.png")
        assert st_t == 200 and "image/png" in ctype_t
        assert img_t.size == img_w.size

        # Perform 2 live perf-gs training steps
        status, state1 = _http_json(f"{base_url}/api/step", method="POST", payload={})
        assert status == 200
        assert state1["captured_count"] == 2
        assert state1["total_iters"] > state0["total_iters"]

        status, state2 = _http_json(f"{base_url}/api/step", method="POST", payload={})
        assert status == 200
        assert state2["captured_count"] == 3
        assert state2["total_iters"] > state1["total_iters"]

        # Updated witness render after 2 steps
        st_w2, _, img_w2 = _http_png(f"{base_url}/api/render/witness.png")
        assert st_w2 == 200
        assert img_w2.size == img_w.size
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


# ---------------------------------------------------------------------------
# Game mode: human picks shots, then an AI opponent replays the same seed
# ---------------------------------------------------------------------------


def test_game_mode_match_against_ai_opponent() -> None:
    server = create_server(host="127.0.0.1", port=0, policy_spec="coverage", budget=4, seed=3)
    base_url = f"http://127.0.0.1:{server.server_address[1]}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"{base_url}/", timeout=5.0) as resp:
            html = resp.read().decode("utf-8")
        assert 'id="playBtn"' in html and 'id="results"' in html

        status, state = _http_json(f"{base_url}/api/state")
        assert status == 200
        assert "game_score" in state and state["game_rules"]["hint_penalty"] > 0

        # No match yet
        status, body = _http_json(f"{base_url}/api/match")
        assert status == 200 and body["match"] is None
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(f"{base_url}/api/match/player.png", timeout=5.0)

        # Human picks the uncaptured candidates with the highest indices
        picks = [i for i in range(len(state["candidates"]) - 1, -1, -1)
                 if i not in state["captured_indices"]][:3]
        for idx in picks:
            status, state = _http_json(f"{base_url}/api/step", method="POST",
                                       payload={"candidate_index": idx})
            assert status == 200
        assert state["done"]
        human_indices = list(state["captured_indices"])

        status, res = _http_json(f"{base_url}/api/match", method="POST",
                                 payload={"opponent": "random", "hints": 2})
        assert status == 200
        m = res["match"]
        assert m["budget"] == 4 and m["seed"] == 3
        assert m["player"]["captured_indices"] == human_indices
        assert m["player"]["hints"] == 2
        assert len(m["opponent"]["history"]) == 4
        assert m["opponent"]["policy_spec"] == "random"
        assert res["state"]["policy_spec"] == "random"
        for side in ("player", "opponent"):
            s = m[side]
            expected = round(
                100 * (s["psnr"] - s["start_psnr"]) - m["travel_pts_per_radius"] * s["travel_norm"]
            )
            assert s["score_curve"][0] == 0 and len(s["score_curve"]) == s["shots"]
            assert s["score"] == expected - m["hint_penalty"] * s["hints"]
        expected_winner = (
            "player" if m["player"]["score"] > m["opponent"]["score"]
            else "opponent" if m["opponent"]["score"] > m["player"]["score"] else "tie"
        )
        assert m["winner"] == expected_winner

        for side in ("player", "opponent"):
            code, ctype, img = _http_png(f"{base_url}/api/match/{side}.png")
            assert code == 200 and ctype == "image/png" and img.size[0] > 0
        status, body = _http_json(f"{base_url}/api/match")
        assert body["match"]["match_id"] == m["match_id"]
    finally:
        server.shutdown()
        server.server_close()
        server.session.close()


def test_game_round_ghost_first_and_saved_demonstration(tmp_path: Path) -> None:
    server = create_server(
        host="127.0.0.1", port=0, policy_spec="coverage", budget=6, seed=0,
        plays_dir=tmp_path / "plays",
    )
    base_url = f"http://127.0.0.1:{server.server_address[1]}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        status, res = _http_json(f"{base_url}/api/round", method="POST",
                                 payload={"opponent": "coverage", "budget": 4, "seed": 11})
        assert status == 200
        ghost, state = res["ghost"], res["state"]
        # AI played first, board is reset to the human's first photo
        assert len(ghost["score_curve"]) == 4 and ghost["score_curve"][0] == 0
        assert len(ghost["captured_indices"]) == 4
        assert "history" not in ghost  # path stays hidden until the reveal
        assert state["captured_count"] == 1 and state["budget"] == 4 and state["game_score"] == 0
        assert state["captured_indices"][0] == ghost["captured_indices"][0]

        picks = [i for i in range(len(state["candidates"]))
                 if i not in state["captured_indices"]][:3]
        for idx in picks:
            _, state = _http_json(f"{base_url}/api/step", method="POST",
                                  payload={"candidate_index": idx})
        assert state["done"]

        status, res = _http_json(f"{base_url}/api/match", method="POST",
                                 payload={"opponent": "coverage", "hints": 0})
        assert status == 200
        m = res["match"]
        # Ghost reused: opponent matches the pre-played curve, and the board still shows the human's run
        assert m["opponent"]["score_curve"] == ghost["score_curve"]
        assert res["state"]["captured_indices"] == m["player"]["captured_indices"]
        assert m["player"]["captured_indices"][1:] == picks

        saved = Path(m["saved_to"])
        assert saved.parent == tmp_path / "plays" and saved.exists()
        record = json.loads(saved.read_text())
        assert record["format"] == "viewfinder-human-play/v1"
        assert record["player"]["captured_indices"][1:] == picks
        assert record["opponent"]["policy_spec"] == "coverage"
    finally:
        server.shutdown()
        server.server_close()
        server.session.close()


def test_pack_splats_layout_and_covariance() -> None:
    from viewfinder_gs.bridge.server import SPLAT_FLOATS, pack_splats

    dtype = np.dtype([("mean", "<f4", 3), ("log_scale", "<f4", 3), ("rot_quat", "<f4", 4),
                      ("opacity", "<f4"), ("sh0", "<f4", 3)])
    rec = np.zeros(3, dtype=dtype)
    rec["mean"] = [[1.0, 2.0, 3.0], [0.0, 0.0, 0.0], [5.0, 2.0, 3.0]]
    rec["log_scale"] = np.log([[2.0, 4.0, 6.0]] * 3)
    # identity; 90 degrees about z (x-axis -> y-axis); identity
    h = np.sqrt(0.5)
    rec["rot_quat"] = [[1, 0, 0, 0], [h, 0, 0, h], [2, 0, 0, 0]]
    rec["opacity"] = [0.0, 3.0, -10.0]  # third one is nearly transparent -> dropped
    rec["sh0"] = [[0.0, 0.0, 0.0], [10.0, -10.0, 0.0], [0.0, 0.0, 0.0]]

    rest = np.arange(3 * 12, dtype=np.float32).reshape(3, 12)  # degree-2 width; only band 1 is kept
    blob = pack_splats(rec, np.array([1.0, 2.0, 3.0]), 2.0, sh_rest=rest)
    rows = np.frombuffer(blob, dtype="<f4").reshape(-1, SPLAT_FLOATS)
    assert rows.shape == (2, SPLAT_FLOATS)
    # positions normalized by (p - center) / radius
    np.testing.assert_allclose(rows[0, 0:3], [0, 0, 0], atol=1e-6)
    np.testing.assert_allclose(rows[1, 0:3], [-0.5, -1.0, -1.5], atol=1e-6)
    # identity rotation: diag(scale/radius)^2 = diag(1, 4, 9); order c00 c01 c02 c11 c12 c22
    np.testing.assert_allclose(rows[0, 3:9], [1, 0, 0, 4, 0, 9], atol=1e-5)
    # 90 degrees about z swaps the x and y extents
    np.testing.assert_allclose(rows[1, 3:9], [4, 0, 0, 1, 0, 9], atol=1e-5)
    np.testing.assert_allclose(rows[0, 9:13], [0.5, 0.5, 0.5, 0.5], atol=1e-6)
    c0 = 0.28209479177387814  # base colour is left unclamped for the viewer's SH evaluation
    np.testing.assert_allclose(rows[1, 9:12], [0.5 + 10 * c0, 0.5 - 10 * c0, 0.5], atol=1e-5)
    np.testing.assert_allclose(rows[1, 13:22], rest[1, :9], atol=1e-6)
    no_sh = np.frombuffer(pack_splats(rec, np.array([1.0, 2.0, 3.0]), 2.0), dtype="<f4")
    np.testing.assert_allclose(no_sh.reshape(-1, SPLAT_FLOATS)[:, 13:22], 0.0)
    assert pack_splats(rec[:0], np.zeros(3), 1.0) == b""
