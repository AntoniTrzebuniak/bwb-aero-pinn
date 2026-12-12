"""Persistent run logging and quick no-grad field diagnostics."""

from __future__ import annotations

import logging
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
from modulus.sym.models.arch import Arch

from src.case import WingCase

logger = logging.getLogger(__name__)

_FILE_HANDLER_ATTR = "_wing_pinn_file_handler"


def setup_run_logging(log_file) -> logging.Handler:
    """Attach an append-mode FileHandler to the root logger (console unchanged).

    Captures `src.*`, `__main__` and `modulus.*` (and anything else that
    propagates to root). Safe to call once per process; repeated calls with the
    same path are no-ops, a different path replaces the previous file handler.
    """
    from pathlib import Path

    path = Path(log_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.setLevel(logging.INFO)

    existing = getattr(root, _FILE_HANDLER_ATTR, None)
    if existing is not None:
        if getattr(existing, "baseFilename", None) == str(path.resolve()):
            return existing
        root.removeHandler(existing)
        existing.close()

    handler = logging.FileHandler(path, mode="a", encoding="utf-8")
    handler.setLevel(logging.INFO)
    handler.setFormatter(
        logging.Formatter("[%(asctime)s] %(name)s - %(levelname)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    )
    root.addHandler(handler)
    setattr(root, _FILE_HANDLER_ATTR, handler)
    # Ensure modulus loggers propagate to root (they usually do).
    for name in ("modulus", "modulus.sym", "__main__"):
        logging.getLogger(name).propagate = True
    logging.getLogger(__name__).info("Run log file: %s", path.resolve())
    return handler


def _predict_star(flow_net: Arch, pts_star: np.ndarray, device: torch.device) -> Dict[str, np.ndarray]:
    """Forward pass in solver units (no_grad)."""
    t = torch.tensor(pts_star, dtype=torch.float32, device=device)
    invar = {name: t[:, i : i + 1] for i, name in enumerate(("x", "y", "z"))}
    flow_net.eval()
    with torch.no_grad():
        out = flow_net(invar)
    return {k: v.detach().float().cpu().numpy().reshape(-1) for k, v in out.items()}


def log_field_diagnostics(
    flow_net: Arch,
    case: WingCase,
    tag: str,
    *,
    n_fluid: int = 4096,
    n_wing: int = 2048,
    seed: int = 0,
) -> Dict[str, float]:
    """Log SI min/mean/max of u,v,w,p and RMSE(u-u_inf) in fluid and on the wing."""
    device = next(flow_net.parameters()).device
    geo, scales = case.geometry, case.scales
    u_inf = np.asarray(case.conditions.velocity, dtype=np.float64)

    fluid = geo.fluid.sample_interior(int(n_fluid), quasirandom=False)
    wing = geo.wing.sample_boundary(int(n_wing), criteria=geo.criteria.wing)
    pts_f = np.concatenate([fluid["x"], fluid["y"], fluid["z"]], axis=1)
    pts_w = np.concatenate([wing["x"], wing["y"], wing["z"]], axis=1)

    pred_f = _predict_star(flow_net, pts_f, device)
    pred_w = _predict_star(flow_net, pts_w, device)

    def to_si(pred: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        return {
            "u": scales.to_si_velocity(pred["u"]),
            "v": scales.to_si_velocity(pred["v"]),
            "w": scales.to_si_velocity(pred["w"]),
            "p": scales.to_si_pressure(pred["p"]),
        }

    si_f, si_w = to_si(pred_f), to_si(pred_w)
    stats: Dict[str, float] = {}
    for region, si in (("fluid", si_f), ("wing", si_w)):
        for key in ("u", "v", "w", "p"):
            arr = si[key]
            stats[f"{region}_{key}_min"] = float(arr.min())
            stats[f"{region}_{key}_mean"] = float(arr.mean())
            stats[f"{region}_{key}_max"] = float(arr.max())
        rmse = float(
            np.sqrt(
                np.mean(
                    (si["u"] - u_inf[0]) ** 2 + (si["v"] - u_inf[1]) ** 2 + (si["w"] - u_inf[2]) ** 2
                )
            )
        )
        stats[f"{region}_vel_rmse_vs_inf"] = rmse

    logger.info(
        "Field diag [%s]: fluid u[min/mean/max]=%.3f/%.3f/%.3f m/s  p=%.3f/%.3f/%.3f Pa  "
        "RMSE(u-u_inf)=%.3f m/s | wing RMSE(u-u_inf)=%.3f m/s  wing |u|_mean=%.3f m/s",
        tag,
        stats["fluid_u_min"],
        stats["fluid_u_mean"],
        stats["fluid_u_max"],
        stats["fluid_p_min"],
        stats["fluid_p_mean"],
        stats["fluid_p_max"],
        stats["fluid_vel_rmse_vs_inf"],
        stats["wing_vel_rmse_vs_inf"],
        float(np.mean(np.sqrt(si_w["u"] ** 2 + si_w["v"] ** 2 + si_w["w"] ** 2))),
    )
    return stats


def log_optimizer_lr(optimizer: Optional[object], tag: str) -> None:
    if optimizer is None:
        logger.info("LR diag [%s]: optimizer not ready", tag)
        return
    groups = getattr(optimizer, "param_groups", None)
    if not groups:
        logger.info("LR diag [%s]: no param_groups", tag)
        return
    lrs = [float(g.get("lr", float("nan"))) for g in groups]
    logger.info("LR diag [%s]: %s", tag, ", ".join(f"{lr:.6g}" for lr in lrs))


def sample_network_outputs(
    flow_net: Arch,
    pts_star: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Public helper for continuity checks (solver units)."""
    device = next(flow_net.parameters()).device
    return _predict_star(flow_net, pts_star, device)
