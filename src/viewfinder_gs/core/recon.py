"""Final reconstruction from a chosen photo set.

The RL environment trains only a few dozen iterations per photo so episodes
stay fast. A real capture ends with one proper 3DGS optimisation over the photos
that were taken. This module runs that step, so the question "is the splat
usable after N photos?" can be answered honestly.

Initialisation modes:
- ``random_cloud``: zero prior (no SfM points at all).
- ``colmap_subset``: SfM points observed by at least ``min_track`` of the
  *captured* views only. This approximates running SfM on just those photos;
  points seen only by uncaptured or held-out views are never used.
- ``colmap_full``: every SfM point (an upper-bound reference that leaks data).
"""

from __future__ import annotations

import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from viewfinder_gs.core.scene import SceneBundle


def _sparse_dir(scene_dir: Path) -> Path:
    for cand in (scene_dir / "sparse" / "0", scene_dir / "sparse"):
        if (cand / "points3D.bin").exists():
            return cand
    raise FileNotFoundError(f"No binary COLMAP model under {scene_dir}/sparse")


def _image_names_by_id(path: Path) -> dict[int, str]:
    out: dict[int, str] = {}
    with path.open("rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        for _ in range(n):
            (image_id,) = struct.unpack("<i", f.read(4))
            f.seek(32 + 24 + 4, 1)
            name = b""
            while (c := f.read(1)) != b"\x00":
                name += c
            (n2d,) = struct.unpack("<Q", f.read(8))
            f.seek(n2d * 24, 1)
            out[image_id] = name.decode("utf-8")
    return out


def point_tracks(scene: SceneBundle) -> list[np.ndarray]:
    """For each SfM point (in file order), the scene camera indices that observe it."""
    cache = getattr(scene, "_vf_point_tracks", None)
    if cache is not None:
        return cache
    sp = _sparse_dir(Path(scene.scene_dir))
    id_to_name = _image_names_by_id(sp / "images.bin")
    name_to_idx = {e.image_name: i for i, e in enumerate(scene.colmap.images)}
    id_to_idx = {k: name_to_idx.get(v, -1) for k, v in id_to_name.items()}
    tracks: list[np.ndarray] = []
    hdr = struct.Struct("<Q3d3BdQ")
    with (sp / "points3D.bin").open("rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        for _ in range(n):
            *_, tlen = hdr.unpack(f.read(hdr.size))
            elems = np.frombuffer(f.read(tlen * 8), dtype="<i4").reshape(-1, 2)
            idx = np.unique([id_to_idx.get(int(i), -1) for i in elems[:, 0]])
            tracks.append(idx[idx >= 0].astype(np.int32))
    if len(tracks) != scene.colmap.initial_points["means"].shape[0]:
        raise RuntimeError("points3D.bin order does not match the loaded initial points")
    object.__setattr__(scene, "_vf_point_tracks", tracks)
    return tracks


def subset_initial_points(
    scene: SceneBundle, views: list[int], min_track: int = 2
) -> dict[str, np.ndarray]:
    """SfM points seen by >= ``min_track`` of ``views``, with scales recomputed on the subset."""
    from scipy.spatial import cKDTree

    vset = np.zeros(scene.n_cameras, dtype=bool)
    vset[np.asarray(views, dtype=int)] = True
    tracks = point_tracks(scene)
    keep = np.fromiter((int(vset[t].sum()) >= min_track for t in tracks), dtype=bool, count=len(tracks))
    full = scene.colmap.initial_points
    pts = {k: np.ascontiguousarray(v[keep]) for k, v in full.items()}
    n = pts["means"].shape[0]
    if n >= 4:
        d, _ = cKDTree(pts["means"]).query(pts["means"], k=4)
        knn = np.sqrt(np.clip((d[:, 1:] ** 2).mean(-1), 1e-7, None)).astype(np.float32)
        pts["log_scales"] = np.repeat(np.log(knn)[:, None], 3, axis=1).astype(np.float32)
    return pts


@dataclass
class ReconResult:
    psnr: float
    ssim: float
    n_views: int
    n_init_points: int
    worst_psnr: float
    n_gaussians: int
    iters: int
    seconds: float


def reconstruct(
    scene: SceneBundle,
    views: list[int],
    *,
    iters: int = 3000,
    init: str = "colmap_subset",
    sh_degree: int = 1,
    max_splats: int = 300_000,
    seed: int = 0,
    device: Any = None,
    slang_sessions: Any = None,
    return_trainer: bool = False,
    densify_frac: float = 0.6,
    min_track: int = 2,
    **trainer_kw: Any,
) -> ReconResult | tuple[ReconResult, Any]:
    """Train a fresh 3DGS on ``views`` for ``iters`` iterations and evaluate on held-out views."""
    from viewfinder_gs.core.trainer import IncrementalGSTrainer

    views = [int(v) for v in dict.fromkeys(views)]
    t0 = time.perf_counter()
    kw: dict[str, Any] = {
        "max_splats": max_splats,
        "sh_degree": sh_degree,
        "lr_horizon": iters,
        "densify_to": int(iters * densify_frac),
        "recent_view_prob": 0.0,
        "stream_targets": True,
        "device": device,
        "slang_sessions": slang_sessions,
    }
    kw.update(trainer_kw)
    if init == "random_cloud":
        trainer = IncrementalGSTrainer(scene, init_mode="random_cloud", **kw)
        n_init = trainer.init_num_points
    else:
        trainer = IncrementalGSTrainer(scene, init_mode="colmap", **kw)
        if init == "colmap_subset":
            pts = subset_initial_points(scene, views, min_track=min_track)
            if pts["means"].shape[0] < 16:  # too few triangulated points: fall back
                trainer.close()
                return reconstruct(scene, views, iters=iters, init="random_cloud", sh_degree=sh_degree,
                                   max_splats=max_splats, seed=seed, device=device,
                                   slang_sessions=slang_sessions, return_trainer=return_trainer,
                                   densify_frac=densify_frac, min_track=min_track, **trainer_kw)
            trainer._initial_points = pts
        n_init = int(trainer._initial_points["means"].shape[0])
    metrics = trainer.reset(views, seed=seed, init_steps=iters)
    from viewfinder_gs.core.trainer import psnr_image

    per_view = [
        psnr_image(trainer.render_view(c), scene.targets_srgb[c][..., :3]) for c in scene.eval_indices
    ]
    res = ReconResult(
        psnr=float(metrics.eval_psnr), ssim=float(metrics.eval_ssim), n_views=len(views),
        worst_psnr=float(min(per_view)) if per_view else float("nan"),
        n_init_points=n_init, n_gaussians=int(metrics.n_gaussians), iters=iters,
        seconds=time.perf_counter() - t0,
    )
    if return_trainer:
        return res, trainer
    trainer.close()
    return res


# Final-reconstruction recipe found by hill-climbing sparse captures (colab/recon_hillclimb.py).
HD_RECIPE: dict[str, Any] = {
    "init": "colmap_subset",
    "iters": 7000,
    "grad_thresh": 0.005,
    "densify_frac": 0.7,
    "densify_every": 200,
    "sh_degree": 0,
    "ssim_weight": 0.4,
}

# "Usable" relative to the same scene reconstructed from every candidate photo:
# structure close to the best achievable (SSIM), colour error within a few dB, and
# no held-out view that is broken (worst-view PSNR floor).
USABLE_SSIM_FRAC = 0.88
USABLE_PSNR_GAP_DB = 4.0
USABLE_WORST_PSNR_DB = 15.0


def is_usable(res: ReconResult, ceiling: dict[str, float] | None) -> dict[str, Any]:
    reasons: list[str] = []
    floor = USABLE_WORST_PSNR_DB
    if ceiling and "worst" in ceiling:
        # Some scenes have a hard held-out view even with every photo; judge relative to that.
        floor = min(floor, float(ceiling["worst"]) - 3.0)
    if res.worst_psnr < floor:
        reasons.append("some angles are broken (too few photos on one side)")
    if ceiling:
        if res.ssim < USABLE_SSIM_FRAC * ceiling["ssim"]:
            reasons.append("fine structure is still blurry")
        if res.psnr < ceiling["psnr"] - USABLE_PSNR_GAP_DB:
            reasons.append("colours and shading are off")
        quality = 100.0 * res.ssim / max(ceiling["ssim"], 1e-6)
    else:
        quality = 100.0 * res.ssim
    return {"usable": not reasons, "reasons": reasons, "quality_pct": round(min(quality, 100.0), 1)}


def cross_check(
    scene: SceneBundle,
    views: list[int],
    *,
    hold_every: int = 7,
    iters: int = 3000,
    device: Any = None,
    slang_sessions: Any = None,
) -> dict[str, float]:
    """Leave-some-out self-check that needs only the captured photos.

    Holds back every ``hold_every``-th captured photo, rebuilds from the rest with the
    HD recipe, and scores the rebuild on the held-back photos. Returns mean/worst
    PSNR and mean SSIM on those photos (no held-out evaluation views are touched).
    """
    from viewfinder_gs.core.trainer import psnr_image, ssim_image

    views = [int(v) for v in dict.fromkeys(views)]
    held = views[hold_every // 2 :: hold_every]
    keep = [v for v in views if v not in set(held)]
    if len(held) < 2 or len(keep) < 2:
        return {"cv_psnr": float("nan"), "cv_ssim": float("nan"), "cv_worst": float("nan"),
                "cv_held": len(held)}
    recipe = dict(HD_RECIPE, iters=iters)
    _res, tr = reconstruct(scene, keep, device=device, slang_sessions=slang_sessions,
                           return_trainer=True, **recipe)
    try:
        ps, ss = [], []
        for c in held:
            img = tr.render_view(c)
            tgt = scene.targets_srgb[c][..., :3]
            ps.append(psnr_image(img, tgt))
            ss.append(ssim_image(img, tgt))
    finally:
        tr.close()
    return {"cv_psnr": float(sum(ps) / len(ps)), "cv_ssim": float(sum(ss) / len(ss)),
            "cv_worst": float(min(ps)), "cv_held": len(held)}


# "You can stop now" rule, calibrated on 16 capture sequences over 4 scenes
# (colab/cv_calibrate.py). It uses only the player's own photos: the leave-out
# self-check must be good enough AND have stopped improving. On the calibration
# data it never said "stop" before the splat was usable; it is conservative
# (typically ~20 photos past the true minimum).
STOP_RULE = {
    "min_cv_ssim": 0.65,
    "max_ssim_gain_per_10": 0.03,
    "max_psnr_gain_per_10": 0.6,
    "min_cv_worst": 18.0,
    "min_photo_gap": 5,
}


def stop_advice(history: list[dict[str, float]]) -> dict[str, Any]:
    """``history``: cross-check results with ``n`` (photos), oldest first."""
    if not history:
        return {"done": False, "reason": "No check yet."}
    cur = history[-1]
    prev = next((h for h in reversed(history[:-1])
                 if cur["n"] - h["n"] >= STOP_RULE["min_photo_gap"]), None)
    reasons: list[str] = []
    if cur["cv_ssim"] < STOP_RULE["min_cv_ssim"]:
        reasons.append("the photos don't yet predict each other well")
    if cur["cv_worst"] < STOP_RULE["min_cv_worst"]:
        reasons.append("at least one angle is still poorly covered")
    if prev is None:
        reasons.append(f"check again after {STOP_RULE['min_photo_gap']} more photos to see if it is still improving")
        gain = None
    else:
        k = 10.0 / (cur["n"] - prev["n"])
        gain = {"ssim_per_10": (cur["cv_ssim"] - prev["cv_ssim"]) * k,
                "psnr_per_10": (cur["cv_psnr"] - prev["cv_psnr"]) * k}
        if gain["ssim_per_10"] > STOP_RULE["max_ssim_gain_per_10"] or \
                gain["psnr_per_10"] > STOP_RULE["max_psnr_gain_per_10"]:
            reasons.append("more photos are still clearly improving the model")
    return {"done": not reasons, "reasons": reasons, "gain": gain, "check": cur}
