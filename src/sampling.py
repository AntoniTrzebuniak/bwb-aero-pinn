"""Near-field collocation sampling (box AABB or smooth SDF-weighted)."""

from __future__ import annotations

import logging
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np

from src.case import WingCase
from src.geometry import BoxBounds

logger = logging.getLogger(__name__)


def near_field_mode(cfg_near: Mapping[str, Any]) -> str:
    return str(cfg_near.get("mode", "box")).lower().strip()


def sample_near_field_sdf(
    case: WingCase,
    cfg_near: Mapping[str, Any],
    n_points: int,
    seed: int = 0,
) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    """Importance-sample fluid points with density decaying smoothly with wall distance.

    Candidates are drawn uniformly in the tunnel (wing interior excluded via
    `fluid.sdf > 0`). Wall distance `d` uses `|wing.sdf|` (Tessellation: >0 inside
    the solid, <0 in the fluid — magnitude is the distance to the wing surface,
    *not* to the tunnel walls). Weights:

        exp:   p ∝ exp(-d / decay_length) + base_prob  [+ optional wake_boost]
        power: p ∝ 1 / (d + eps)^gamma + base_prob     [+ optional wake_boost]

    Returns invar dict with keys x,y,z,area (area = 1 for normalize_by_area) and
    distance-quantile stats for logging.
    """
    if n_points <= 0:
        raise ValueError("n_points must be positive")
    geo = case.geometry
    tb = geo.tunnel_bounds
    lo = np.array(tb.lower, dtype=np.float64)
    hi = np.array(tb.upper, dtype=np.float64)
    mult = max(int(cfg_near.get("candidate_multiplier", 6)), 1)
    n_cand = max(mult * n_points, n_points)
    decay = str(cfg_near.get("sdf_decay", "exp")).lower()
    decay_length = float(cfg_near.get("decay_length", 0.4))
    eps = float(cfg_near.get("eps", 0.03))
    gamma = float(cfg_near.get("gamma", 1.5))
    base_prob = float(cfg_near.get("base_prob", 0.05))
    wake_boost = float(cfg_near.get("wake_boost", 0.0))
    chord = float(case.geometry.dims.chord / case.geometry.length_scale)  # = 1 when nondim by chord
    # wing TE / mid-z in solver units for optional wake belt
    te_x = float(geo.wing_bounds.x_max)
    z_mid = 0.5 * (geo.wing_bounds.z_min + geo.wing_bounds.z_max)
    wake_half = 0.15 * chord

    rng = np.random.default_rng(seed)
    # rejection sample fluid candidates (wing.sdf < 0 and inside tunnel via fluid.sdf)
    pts_list = []
    attempts = 0
    need = n_cand
    while sum(len(p) for p in pts_list) < n_cand and attempts < 20:
        attempts += 1
        batch = max(need * 2, 8192)
        cand = rng.uniform(lo, hi, size=(batch, 3))
        invar = {"x": cand[:, 0:1], "y": cand[:, 1:2], "z": cand[:, 2:3]}
        in_fluid = geo.fluid.sdf(invar, {})["sdf"].reshape(-1) > 0.0
        kept = cand[in_fluid]
        pts_list.append(kept)
        need = n_cand - sum(len(p) for p in pts_list)
    pts = np.vstack(pts_list)[:n_cand]
    if pts.shape[0] < n_points:
        raise RuntimeError(
            f"SDF near-field sampling: only {pts.shape[0]} fluid candidates (need {n_points})"
        )

    invar = {"x": pts[:, 0:1], "y": pts[:, 1:2], "z": pts[:, 2:3]}
    # Tessellation sdf: positive inside solid → distance in fluid is -sdf
    wing_sdf = geo.wing.sdf(invar, {})["sdf"].reshape(-1)
    d = np.abs(wing_sdf).astype(np.float64)

    if decay == "exp":
        if decay_length <= 0.0:
            raise ValueError("near_field.decay_length must be > 0 for sdf_decay=exp")
        w = np.exp(-d / decay_length) + base_prob
    elif decay == "power":
        w = 1.0 / np.power(d + max(eps, 1e-12), gamma) + base_prob
    else:
        raise ValueError(f"Unknown near_field.sdf_decay '{decay}' (use 'exp' or 'power')")

    if wake_boost > 0.0:
        in_wake = (pts[:, 0] > te_x) & (np.abs(pts[:, 2] - z_mid) < wake_half)
        w = w + wake_boost * in_wake.astype(np.float64)

    w = np.maximum(w, 0.0)
    if not np.isfinite(w).all() or float(w.sum()) <= 0.0:
        raise RuntimeError("SDF near-field sampling: invalid weights")
    p = w / w.sum()
    idx = rng.choice(pts.shape[0], size=n_points, replace=False, p=p)
    sel = pts[idx]
    d_sel = d[idx]
    stats = {
        "n_candidates": float(pts.shape[0]),
        "n_selected": float(n_points),
        "d_min": float(d_sel.min()),
        "d_p10": float(np.quantile(d_sel, 0.10)),
        "d_p50": float(np.quantile(d_sel, 0.50)),
        "d_p90": float(np.quantile(d_sel, 0.90)),
        "d_max": float(d_sel.max()),
        "decay": 0.0,  # placeholder for logger; mode string logged separately
    }
    logger.info(
        "SDF near-field sampling (%s): %d from %d candidates | d quantiles "
        "min=%.4g p10=%.4g p50=%.4g p90=%.4g max=%.4g (solver chords)",
        decay,
        n_points,
        pts.shape[0],
        stats["d_min"],
        stats["d_p10"],
        stats["d_p50"],
        stats["d_p90"],
        stats["d_max"],
    )
    invar_out = {
        "x": sel[:, 0:1].astype(np.float32),
        "y": sel[:, 1:2].astype(np.float32),
        "z": sel[:, 2:3].astype(np.float32),
        # unit area: normalize_by_area rescales lambdas to the configured targets
        "area": np.ones((n_points, 1), dtype=np.float32),
    }
    return invar_out, stats
