"""Unit and integration tests for `viewfinder_gs.arena` and `viewfinder_gs.bridge`."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from viewfinder_gs.arena import (
    EpisodeTape,
    StepRecord,
    aggregate_leaderboard,
    compute_episode_summary,
    default_milestones,
    format_leaderboard_markdown,
    format_leaderboard_table,
    render_progress_strip,
    run_arena,
)
from viewfinder_gs.arena.cli import main as arena_cli_main
from viewfinder_gs.bridge import (
    CameraPose,
    CoachingInstruction,
    LiveAdapter,
    compute_coaching_deltas,
    create_server,
    format_coaching_text,
    generate_candidate_ring,
)
from viewfinder_gs.core import SceneBundle
from viewfinder_gs.env import (
    CANDIDATE_FEATURE_DIM,
    GLOBAL_STATE_DIM,
    CoverageHeuristicPolicy,
    FarthestViewPolicy,
    RandomPolicy,
)

TRUCK_SCENE = Path(__file__).resolve().parent.parent / "datasets" / "tandt" / "truck"


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


# ---------------------------------------------------------------------------
# 1. EpisodeTape & StepRecord serialization / summary metrics
# ---------------------------------------------------------------------------


def test_episode_tape_roundtrip_and_summary(tmp_path: Path) -> None:
    steps = [
        StepRecord(
            step=0,
            chosen_cam_idx=3,
            camera_pos=[1.0, 0.0, 0.0],
            psnr=14.0,
            ssim=0.50,
            delta_psnr=0.0,
            travel_dist=0.0,
            n_gaussians=10_000,
            step_time_s=0.10,
            action_idx=2,
            reward=0.0,
        ),
        StepRecord(
            step=1,
            chosen_cam_idx=12,
            camera_pos=[0.0, 1.0, 0.0],
            psnr=18.0,
            ssim=0.65,
            delta_psnr=4.0,
            travel_dist=1.414,
            n_gaussians=14_000,
            step_time_s=0.15,
            action_idx=10,
            reward=4.0,
        ),
        StepRecord(
            step=2,
            chosen_cam_idx=25,
            camera_pos=[-1.0, 0.0, 0.0],
            psnr=22.0,
            ssim=0.78,
            delta_psnr=4.0,
            travel_dist=1.414,
            n_gaussians=19_000,
            step_time_s=0.12,
            action_idx=21,
            reward=4.0,
        ),
    ]

    tape = EpisodeTape(
        scene="truck",
        backend="mock",
        policy_name="coverage",
        seed=7,
        budget=2,
        steps=steps,
        metadata={"note": "unit-test"},
    )

    assert tape.final_psnr == pytest.approx(22.0)
    assert tape.psnr_auc == pytest.approx(18.0)  # ((14+18)/2 + (18+22)/2) / 2 = 18.0
    assert tape.final_ssim == pytest.approx(0.78)
    assert tape.total_travel == pytest.approx(2.828)
    assert tape.total_time_s == pytest.approx(0.37)
    assert tape.final_gaussians == 19_000

    out_file = tmp_path / "tapes" / "coverage_seed7.json"
    saved = tape.save(out_file)
    assert saved.exists()

    reloaded = EpisodeTape.load(saved)
    assert reloaded.scene == "truck"
    assert reloaded.backend == "mock"
    assert reloaded.policy_name == "coverage"
    assert reloaded.seed == 7
    assert reloaded.budget == 2
    assert len(reloaded.steps) == 3
    assert reloaded.steps[1].chosen_cam_idx == 12
    assert reloaded.steps[1].camera_pos == pytest.approx([0.0, 1.0, 0.0])
    assert reloaded.summary == pytest.approx(compute_episode_summary(steps))


def test_render_progress_strip_creates_valid_png(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    frames = [
        (1, 15.2, rng.random((32, 48, 3), dtype=np.float32)),
        (5, 20.4, rng.random((32, 48, 3), dtype=np.float32)),
        (10, 24.8, rng.random((32, 48, 3), dtype=np.float32)),
    ]
    gt = rng.random((32, 48, 3), dtype=np.float32)
    out_png = tmp_path / "strip.png"
    render_progress_strip(frames, out_png, gt_image=gt, title="truck | coverage | seed=0")

    assert out_png.exists()
    with Image.open(out_png) as img:
        assert img.format == "PNG"
        assert img.mode == "RGB"
        # 4 tiles of width 48 + padding
        assert img.size[0] > 4 * 48
        assert img.size[1] > 32


# ---------------------------------------------------------------------------
# 2. Arena runner & CLI over mock backend
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.skipif(not TRUCK_SCENE.exists(), reason="datasets/tandt/truck not present")
def test_arena_runner_and_cli_mock_backend(tmp_path: Path) -> None:
    out_dir = tmp_path / "arena_out"
    result = run_arena(
        scene_path=TRUCK_SCENE,
        policies=["random", "farthest", "coverage"],
        budget=6,
        seeds=[0, 1],
        backend="mock",
        out_dir=out_dir,
        steps_per_view=10,
        downsample=8,
        save_strips=True,
    )

    assert len(result.tapes) == 6
    assert len(result.tape_paths) == 6
    assert len(result.strip_paths) == 6
    assert len(result.leaderboard_rows) == 3

    # Every tape should have step 0 + 6 policy steps, with unique camera selections
    for tape_path in result.tape_paths:
        assert tape_path.exists()
        tape = EpisodeTape.load(tape_path)
        assert len(tape.steps) == 7
        cam_ids = [s.chosen_cam_idx for s in tape.steps]
        assert len(set(cam_ids)) == len(cam_ids)
        assert tape.final_psnr > tape.steps[0].psnr

    # Every progress strip PNG should open cleanly
    for strip_path in result.strip_paths:
        assert strip_path.exists()
        with Image.open(strip_path) as img:
            assert img.format == "PNG"
            assert img.size[0] > 0 and img.size[1] > 0

    # Leaderboard artifacts
    md_path = out_dir / "leaderboard.md"
    json_path = out_dir / "leaderboard.json"
    assert md_path.exists()
    assert json_path.exists()
    md_text = md_path.read_text(encoding="utf-8")
    assert "`coverage`" in md_text
    assert "`farthest`" in md_text
    assert "`random`" in md_text

    # Re-formatting helpers produce consistent tables
    rows = aggregate_leaderboard(result.tapes)
    assert len(rows) == 3
    assert "Final PSNR" in format_leaderboard_table(rows, scene="truck", backend="mock", budget=6)
    assert "| Rank |" in format_leaderboard_markdown(rows, scene="truck", backend="mock", budget=6)
    assert default_milestones(15) == [1, 5, 10, 15]

    # CLI entrypoint smoke test
    cli_out = tmp_path / "cli_out"
    rc = arena_cli_main(
        [
            "--scene",
            str(TRUCK_SCENE),
            "--policies",
            "random",
            "coverage",
            "--budget",
            "5",
            "--seeds",
            "0",
            "--backend",
            "mock",
            "--downsample",
            "8",
            "--out",
            str(cli_out),
        ]
    )
    assert rc == 0
    assert (cli_out / "leaderboard.md").exists()
    assert len(list((cli_out / "tapes").glob("*.json"))) == 2
    assert len(list((cli_out / "strips").glob("*.png"))) == 2


# ---------------------------------------------------------------------------
# 3. LiveAdapter geometry math & policy wrapping
# ---------------------------------------------------------------------------


def test_coaching_geometry_and_text_formatting() -> None:
    # Camera at origin facing -Z, world up is +Y -> right is +X
    dr, du, df, yaw, pitch = compute_coaching_deltas(
        current_pos=[0.0, 0.0, 0.0],
        current_forward=[0.0, 0.0, -1.0],
        target_pos=[-0.7, 0.3, 0.0],
        target_look_dir=[np.sin(np.radians(25.0)), 0.0, -np.cos(np.radians(25.0))],
        world_up=[0.0, 1.0, 0.0],
    )
    assert dr == pytest.approx(-0.7, abs=1e-6)
    assert du == pytest.approx(0.3, abs=1e-6)
    assert df == pytest.approx(0.0, abs=1e-6)
    assert yaw == pytest.approx(25.0, abs=1e-4)
    assert pitch == pytest.approx(0.0, abs=1e-4)

    text, badge = format_coaching_text(dr, du, df, yaw, pitch, next_shot=4, budget=15)
    assert text == "Move 0.7m left, 0.3m up, turn right 25° — capture photo 4/15"
    assert badge == "Photo 4/15"


def test_live_adapter_with_heuristic_policies() -> None:
    positions, look_dirs = generate_candidate_ring(
        scene_center=(0.0, 0.0, 0.0),
        scene_radius=2.5,
        num_candidates=16,
        elevations_deg=(15.0, 40.0),
    )
    assert positions.shape == (16, 3)
    assert look_dirs.shape == (16, 3)
    # All look_dirs should be unit length
    assert np.allclose(np.linalg.norm(look_dirs, axis=1), 1.0, atol=1e-5)

    for policy in [RandomPolicy(seed=0), FarthestViewPolicy(), CoverageHeuristicPolicy()]:
        policy.reset(seed=0)
        adapter = LiveAdapter(
            policy,
            scene_center=(0.0, 0.0, 0.0),
            scene_radius=2.5,
            budget=6,
            num_candidates=16,
        )

        # Verify observation schema matches ViewfinderEnv
        init_pose = CameraPose(
            position=adapter.candidate_positions[0].tolist(),
            forward=adapter.candidate_look_dirs[0].tolist(),
        )
        obs, mask = adapter.build_observation(init_pose, [init_pose], captured_indices=[0])
        assert obs["candidate_features"].shape == (16, CANDIDATE_FEATURE_DIM)
        assert obs["global_state"].shape == (GLOBAL_STATE_DIM,)
        assert obs["action_mask"].shape == (16,)
        assert mask.dtype == np.bool_
        assert not mask[0]
        assert int(mask.sum()) == 15

        captured_indices = [0]
        captured_poses = [init_pose]
        current_pose = init_pose
        for step in range(2, 7):
            inst = adapter.recommend_next_view(
                current_pose,
                captured_poses,
                captured_indices=captured_indices,
            )
            assert isinstance(inst, CoachingInstruction)
            assert inst.candidate_index not in captured_indices
            assert f"{step}/6" in inst.instruction_text
            assert inst.progress_text == f"Photo {step}/6"

            captured_indices.append(inst.candidate_index)
            current_pose = CameraPose(
                position=adapter.candidate_positions[inst.candidate_index].tolist(),
                forward=adapter.candidate_look_dirs[inst.candidate_index].tolist(),
            )
            captured_poses.append(current_pose)

        # Once budget (6) is reached, adapter returns None
        assert (
            adapter.recommend_next_view(
                current_pose,
                captured_poses,
                captured_indices=captured_indices,
            )
            is None
        )


@pytest.mark.gpu
@pytest.mark.skipif(not TRUCK_SCENE.exists(), reason="datasets/tandt/truck not present")
def test_live_adapter_from_scene() -> None:
    scene = SceneBundle.load(TRUCK_SCENE, downsample=8, load_images=False)
    adapter = LiveAdapter.from_scene(CoverageHeuristicPolicy(), scene, budget=5)
    assert adapter.num_candidates == scene.n_candidates
    init_pose = (
        adapter.candidate_positions[0].tolist(),
        adapter.candidate_look_dirs[0].tolist(),
    )
    inst = adapter.recommend_next_view(init_pose, [init_pose], captured_indices=[0])
    assert inst is not None
    assert inst.candidate_index != 0
    assert "Photo 2/5" == inst.progress_text


# ---------------------------------------------------------------------------
# 4. Bridge HTTP server endpoints
# ---------------------------------------------------------------------------


def test_bridge_server_endpoints() -> None:
    server = create_server(
        host="127.0.0.1",
        port=0,
        policy_spec="coverage",
        budget=4,
        seed=0,
        num_candidates=16,
    )
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        # GET / serves HTML HUD
        with urllib.request.urlopen(f"{base_url}/", timeout=5.0) as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "<title>Viewfinder</title>" in html
            assert 'id="captureBtn"' in html

        # GET /api/health
        status, health = _http_json(f"{base_url}/api/health")
        assert status == 200
        assert health == {"status": "ok"}

        # GET /api/state
        status, state0 = _http_json(f"{base_url}/api/state")
        assert status == 200
        assert state0["policy_name"] == "coverage"
        assert state0["budget"] == 4
        assert state0["captured_count"] == 1
        assert state0["done"] is False
        assert state0["recommendation"] is not None
        first_rec_idx = state0["recommendation"]["candidate_index"]

        # POST /api/step (Demo Mode: follow coach)
        status, state1 = _http_json(
            f"{base_url}/api/step",
            method="POST",
            payload={"mode": "follow_coach"},
        )
        assert status == 200
        assert state1["captured_count"] == 2
        assert first_rec_idx in state1["captured_indices"]
        assert state1["total_travel_m"] > 0.0
        assert state1["recommendation"] is not None
        assert state1["recommendation"]["candidate_index"] != first_rec_idx

        # POST /api/step (live continuous pose)
        status, state2 = _http_json(
            f"{base_url}/api/step",
            method="POST",
            payload={"position": [0.0, 1.0, 2.0], "forward": [0.0, -0.4, -0.9]},
        )
        assert status == 200
        assert state2["captured_count"] == 3

        # POST /api/step (final shot reaches budget -> done=True)
        status, state3 = _http_json(f"{base_url}/api/step", method="POST", payload={})
        assert status == 200
        assert state3["captured_count"] == 4
        assert state3["done"] is True
        assert state3["recommendation"] is None

        # POST /api/reset (switch policy and budget)
        status, reset_state = _http_json(
            f"{base_url}/api/reset",
            method="POST",
            payload={"policy": "farthest", "budget": 5, "seed": 2},
        )
        assert status == 200
        assert reset_state["policy_name"] == "farthest"
        assert reset_state["budget"] == 5
        assert reset_state["captured_count"] == 1
        assert reset_state["done"] is False
        assert reset_state["recommendation"] is not None

        # Error handling: invalid candidate index and unknown route
        status, err_body = _http_json(
            f"{base_url}/api/step",
            method="POST",
            payload={"candidate_index": 999},
        )
        assert status == 400
        assert "error" in err_body

        status, _ = _http_json(f"{base_url}/api/does-not-exist")
        assert status == 404
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)
