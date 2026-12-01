"""CPU-only tests for the final-splat usability rule, the stop rule, and the FPS planner."""

from __future__ import annotations

import numpy as np

from viewfinder_gs.core.recon import ReconResult, is_usable, stop_advice
from viewfinder_gs.env.baselines import PoseFPSPolicy, make_policy
from viewfinder_gs.env.features import (
    CANDIDATE_FEATURE_DIM,
    FEAT_CAPTURED,
    FEAT_LOOK_SLICE,
    FEAT_POS_SLICE,
)

CEIL = {"psnr": 25.0, "ssim": 0.90, "worst": 22.0}


def _res(psnr: float, ssim: float, worst: float) -> ReconResult:
    return ReconResult(psnr=psnr, ssim=ssim, n_views=30, n_init_points=1000, worst_psnr=worst,
                       n_gaussians=1000, iters=7000, seconds=1.0)


def test_usable_when_close_to_ceiling() -> None:
    v = is_usable(_res(22.0, 0.81, 17.0), CEIL)
    assert v["usable"] and not v["reasons"]


def test_not_usable_reasons() -> None:
    v = is_usable(_res(20.0, 0.70, 12.0), CEIL)
    assert not v["usable"]
    assert len(v["reasons"]) == 3


def test_worst_view_floor_is_relative_to_scene() -> None:
    # A scene whose best possible worst view is 12.6 dB should not demand 15 dB.
    hard = {"psnr": 21.0, "ssim": 0.83, "worst": 12.6}
    assert is_usable(_res(19.0, 0.74, 10.0), hard)["usable"]
    assert not is_usable(_res(19.0, 0.74, 9.0), hard)["usable"]


def test_stop_advice_needs_two_checks_and_plateau() -> None:
    first = {"n": 30, "cv_psnr": 19.0, "cv_ssim": 0.70, "cv_worst": 18.5}
    assert not stop_advice([first])["done"]
    still_improving = {"n": 40, "cv_psnr": 20.5, "cv_ssim": 0.76, "cv_worst": 19.0}
    assert not stop_advice([first, still_improving])["done"]
    plateau = {"n": 50, "cv_psnr": 20.7, "cv_ssim": 0.77, "cv_worst": 19.2}
    out = stop_advice([first, still_improving, plateau])
    assert out["done"], out


def test_stop_advice_blocks_on_weak_angle() -> None:
    a = {"n": 40, "cv_psnr": 20.0, "cv_ssim": 0.75, "cv_worst": 16.0}
    b = {"n": 50, "cv_psnr": 20.1, "cv_ssim": 0.755, "cv_worst": 16.5}
    assert not stop_advice([a, b])["done"]


def test_fps_picks_the_pose_farthest_from_captured() -> None:
    n = 4
    feats = np.zeros((n, CANDIDATE_FEATURE_DIM), dtype=np.float32)
    feats[:, FEAT_POS_SLICE] = [[0, 0, 0], [0.1, 0, 0], [1, 0, 0], [0.5, 0, 0]]
    feats[:, FEAT_LOOK_SLICE] = [[0, 0, 1]] * n
    feats[0, FEAT_CAPTURED] = 1.0
    mask = np.array([False, True, True, True])
    assert PoseFPSPolicy().select_action({"candidate_features": feats}, mask) == 2
    assert isinstance(make_policy("fps"), PoseFPSPolicy)


def test_live_session_switches_scenes(monkeypatch) -> None:
    from pathlib import Path

    from conftest import make_synthetic_scene

    from viewfinder_gs.bridge.server import LiveCoachSession
    from viewfinder_gs.core import scene as scene_mod

    sizes = {"alpha": 40, "beta": 32}
    monkeypatch.setattr(
        scene_mod.SceneBundle, "load",
        classmethod(lambda cls, path, **kw: make_synthetic_scene(name=Path(path).name,
                                                                n_cameras=sizes[Path(path).name])),
    )
    s = LiveCoachSession(scene_path="x/alpha", scenes=["x/beta"], backend="mock", budget=4)
    try:
        st = s.get_state()
        assert st["scenes"] == ["alpha", "beta"] and st["scene_key"] == "alpha"
        n_alpha = len(st["candidates"])
        st = s.switch_scene("beta", budget=6)
        assert st["scene_key"] == "beta" and st["budget"] == 6
        assert len(st["candidates"]) < n_alpha and st["captured_count"] == 1
        try:
            s.switch_scene("gamma")
            raise AssertionError("unknown scene accepted")
        except ValueError:
            pass
    finally:
        s.close()
