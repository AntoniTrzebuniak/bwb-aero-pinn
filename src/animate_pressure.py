"""Animate full field-slice panels across training checkpoints as a GIF.

Same 2×2 layout as `field_slice_eta*.png`:
  p | |u|+streamlines
  u | w

Colour scales are frozen across frames (SI):
  p ∈ [-150, 150] Pa,  u / |u| ∈ [0, 18] m/s,  w ∈ [-3, 3] m/s.

Usage
-----
    python -m src.animate_pressure --run-dir outputs/ag25_120cm__run_012_local_minima_escape
    python -m src.animate_pressure --run-dir outputs/... --eta 0.25 --stride 2 --fps 4

Writes:
    <run_dir>/evaluate/eval_final/plots/field_slice_evolution_eta<..>.gif
"""

from __future__ import annotations

import argparse
import io
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import trimesh
from matplotlib.colors import TwoSlopeNorm
from omegaconf import DictConfig, OmegaConf
from PIL import Image

import src.experiment  # noqa: F401  — registers experiment_dir resolver if needed
from evaluate import (
    FlowEvaluator,
    _full_mesh_si,
    _mask_inside_airfoil_2d,
    _section_polyline,
    apply_training_snapshot,
)
from src.case import build_case
from src.experiment import FINAL_CHECKPOINT, MILESTONE_PATTERN, ExperimentPaths, load_checkpoint
from src.model import (
    WallDistanceNet,
    hard_no_slip_enabled,
    make_flow_network,
    make_nodes,
    network_output_shift,
)

logger = logging.getLogger(__name__)

_STAGE_RANK = {
    "escape_freestream_warmup": 0,
    "escape_residual_shift": 1,
    "escape_wing_slip": 2,
    "escape_wing_noslip_ramp": 3,
    "wing_flow": 50,
}

_PANEL_KEYS = ("p", "velocity_magnitude", "u", "w")

# Fixed colour scales for GIF frames (SI units) so the scalebar does not jump.
DEFAULT_PANEL_LIMITS: Dict[str, Tuple[float, float, bool]] = {
    "p": (-150.0, 150.0, True),
    "velocity_magnitude": (0.0, 18.0, False),
    "u": (0.0, 18.0, False),
    "w": (-3.0, 3.0, True),
}


def _stage_rank(stage: Optional[str]) -> Tuple[int, str]:
    if stage is None:
        return (100, "")
    if stage in _STAGE_RANK:
        return (_STAGE_RANK[stage], stage)
    m = re.match(r"stage_(\d+)", stage)
    if m:
        return (10 + int(m.group(1)), stage)
    return (40, stage)


def list_timeline_checkpoints(paths: ExperimentPaths) -> List[Tuple[Optional[str], int, Path]]:
    """Checkpoints in training order: (stage, step, path). `final_model.pt` last if present."""
    items: List[Tuple[Optional[str], int, Path]] = []
    if not paths.checkpoints.is_dir():
        return items
    for p in paths.checkpoints.glob("*.pt"):
        if p.name == FINAL_CHECKPOINT:
            continue
        m = MILESTONE_PATTERN.match(p.name)
        if not m:
            continue
        items.append((m.group("stage"), int(m.group("step")), p))
    items.sort(key=lambda t: (_stage_rank(t[0]), t[1], t[2].name))
    final = paths.checkpoints / FINAL_CHECKPOINT
    if final.is_file():
        items.append((None, 10**9, final))
    return items


def _load_run_cfg(paths: ExperimentPaths) -> DictConfig:
    snap = paths.config_snapshot
    base = OmegaConf.load(Path(__file__).resolve().parents[1] / "conf" / "config.yaml")
    cfg = OmegaConf.merge(base, OmegaConf.load(snap)) if snap.is_file() else base
    if not snap.is_file():
        logger.warning("No config_snapshot.yaml — using conf/config.yaml defaults")
    apply_training_snapshot(cfg, paths)
    return cfg


def _build_slice_grid(
    case,
    mesh_si: trimesh.Trimesh,
    eta: float,
    resolution: Sequence[int],
    margin_chords: Sequence[float],
) -> Dict[str, Any]:
    geo, s = case.geometry, case.scales
    chord = geo.dims.chord
    y_station = float(eta) * 0.5 * geo.dims.span
    wb = geo.wing_bounds
    up, down, vert = (float(m) * chord for m in margin_chords)
    x0 = max(s.to_si_length(geo.tunnel_bounds.x_min), s.to_si_length(wb.x_min) - up)
    x1 = min(s.to_si_length(geo.tunnel_bounds.x_max), s.to_si_length(wb.x_max) + down)
    z_mid = 0.5 * (s.to_si_length(wb.z_min) + s.to_si_length(wb.z_max))
    z0 = max(s.to_si_length(geo.tunnel_bounds.z_min), z_mid - vert)
    z1 = min(s.to_si_length(geo.tunnel_bounds.z_max), z_mid + vert)
    nx, nz = int(resolution[0]), int(resolution[1])
    X, Z = np.meshgrid(np.linspace(x0, x1, nx), np.linspace(z0, z1, nz), indexing="ij")
    pts = np.stack([X.ravel(), np.full(X.size, y_station), Z.ravel()], axis=1)
    section = _section_polyline(mesh_si, y_station)
    inside = _mask_inside_airfoil_2d(X, Z, section, eta=eta, grid_area=(x1 - x0) * (z1 - z0))
    return {
        "X": X,
        "Z": Z,
        "pts": pts,
        "in_fluid": ~inside.ravel(),
        "section": section,
        "chord": chord,
        "x_le": s.to_si_length(wb.x_min),
        "y_station": y_station,
        "eta": float(eta),
        "nx": nx,
        "nz": nz,
    }


def _panel_limits(
    stacks: Optional[Dict[str, np.ndarray]] = None,
    *,
    fixed: Optional[Dict[str, Tuple[float, float, bool]]] = None,
    auto: bool = False,
) -> Dict[str, Tuple[float, float, bool]]:
    """Colour limits per panel. Default: frozen SI ranges (stable GIF scalebar).

    Pass ``auto=True`` to fall back to percentiles over ``stacks`` (legacy).
    """
    if not auto:
        limits = dict(DEFAULT_PANEL_LIMITS)
        if fixed:
            limits.update(fixed)
        return limits
    if stacks is None:
        raise ValueError("auto colour limits require stacked frame data")
    out: Dict[str, Tuple[float, float, bool]] = {}
    for key in _PANEL_KEYS:
        data = stacks[key]
        if key in ("p", "w"):
            lim = float(np.nanpercentile(np.abs(data), 99.0))
            lim = max(lim, 1e-12)
            out[key] = (-lim, lim, True)
        else:
            vmin = float(np.nanpercentile(data, 1.0))
            vmax = float(np.nanpercentile(data, 99.0))
            if np.isclose(vmin, vmax):
                vmin, vmax = vmin - 1e-6, vmax + 1e-6
            out[key] = (vmin, vmax, False)
    return out


def _draw_airfoil(ax: plt.Axes, grid: Dict[str, Any]) -> None:
    sec = grid["section"]
    if sec is None or len(sec) < 3:
        return
    chord, x_le = grid["chord"], grid["x_le"]
    ax.fill((sec[:, 0] - x_le) / chord, sec[:, 1] / chord, color="0.2", zorder=5, lw=0)
    ax.plot((sec[:, 0] - x_le) / chord, sec[:, 1] / chord, color="k", lw=0.6, zorder=6)


def _contour_panel(
    ax: plt.Axes,
    xc: np.ndarray,
    zc: np.ndarray,
    field: np.ndarray,
    title: str,
    cmap: str,
    vmin: float,
    vmax: float,
    diverging: bool,
) -> Any:
    masked = np.ma.masked_invalid(field)
    if diverging:
        lim = max(abs(vmin), abs(vmax), 1e-12)
        norm = TwoSlopeNorm(vmin=-lim, vcenter=0.0, vmax=lim)
        levels = np.linspace(-lim, lim, 41)
        cs = ax.contourf(xc, zc, masked, levels=levels, cmap=cmap, norm=norm, extend="both")
    else:
        levels = np.linspace(vmin, vmax, 41)
        cs = ax.contourf(xc, zc, masked, levels=levels, cmap=cmap, extend="both")
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("x / c")
    ax.set_ylabel("z / c")
    ax.set_aspect("equal")
    return cs


def _render_field_slice_frame(
    frame: Dict[str, np.ndarray],
    grid: Dict[str, Any],
    limits: Dict[str, Tuple[float, float, bool]],
    *,
    title: str,
    cmap: str,
    dcmap: str,
    streamlines: bool,
    streamline_density: float,
    dpi: int,
) -> Image.Image:
    """One GIF frame in the same 2×2 layout as `plot_field_slice`."""
    chord, x_le = grid["chord"], grid["x_le"]
    xc = (grid["X"] - x_le) / chord
    zc = grid["Z"] / chord
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), dpi=dpi)
    panels = [
        (axes[0, 0], "p", "Ciśnienie statyczne p [Pa]", cmap),
        (axes[0, 1], "velocity_magnitude", "|u| [m/s] + linie prądu", cmap),
        (axes[1, 0], "u", "u (strumieniowa) [m/s]", cmap),
        (axes[1, 1], "w", "w (pionowa) [m/s]", dcmap),
    ]
    for ax, key, ttl, cm in panels:
        vmin, vmax, diverging = limits[key]
        cs = _contour_panel(ax, xc, zc, frame[key], ttl, cm, vmin, vmax, diverging)
        fig.colorbar(cs, ax=ax, shrink=0.85, pad=0.02)
        _draw_airfoil(ax, grid)

    ax = axes[0, 1]
    x1d, z1d = xc[:, 0], zc[0, :]
    if streamlines:
        try:
            U = np.ma.masked_invalid(frame["u"].T)
            W = np.ma.masked_invalid(frame["w"].T)
            ax.streamplot(
                x1d,
                z1d,
                U,
                W,
                density=float(streamline_density),
                color="k",
                linewidth=0.45,
                arrowsize=0.6,
                zorder=4,
            )
        except Exception as exc:
            logger.warning("Streamlines skipped: %s", exc)
    ax.set_xlim(x1d.min(), x1d.max())
    ax.set_ylim(z1d.min(), z1d.max())

    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def animate_pressure(
    run_dir: Path,
    *,
    eta: float = 0.50,
    stride: int = 1,
    fps: float = 3.0,
    resolution: Optional[Tuple[int, int]] = None,
    dpi: int = 110,
    streamlines: Optional[bool] = None,
) -> Path:
    paths = ExperimentPaths.from_run_dir(run_dir)
    cfg = _load_run_cfg(paths)
    ev = cfg.custom.evaluate
    plots = ev.get("plots", {}) or {}
    timeline = list_timeline_checkpoints(paths)
    if not timeline:
        raise FileNotFoundError(f"No checkpoints in {paths.checkpoints}")
    if stride > 1:
        timeline = timeline[:: int(stride)]
        final = paths.checkpoints / FINAL_CHECKPOINT
        if final.is_file() and timeline[-1][2] != final:
            timeline.append((None, 10**9, final))

    res = resolution or tuple(int(v) for v in ev.slice_resolution)
    if resolution is None and res[0] * res[1] > 80_000:
        scale = (80_000 / (res[0] * res[1])) ** 0.5
        res = (max(120, int(res[0] * scale)), max(60, int(res[1] * scale)))

    case = build_case(cfg)
    input_bounds = case.geometry.tunnel_bounds if bool(cfg.custom.tunnel.normalise_network_inputs) else None
    distance_net = WallDistanceNet(case.geometry.tunnel_bounds) if hard_no_slip_enabled(cfg) else None
    flow_net = make_flow_network(
        cfg,
        input_bounds=input_bounds,
        output_shift=network_output_shift(cfg, case.scales),
        distance_net=distance_net,
    )
    nodes = make_nodes(flow_net, case.scales)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    flow_net.to(device).eval()
    evaluator = FlowEvaluator(
        nodes, case, batch_size=int(ev.batch_size), mirror=bool(ev.get("mirror_half_model", True))
    )
    mesh_si = _full_mesh_si(case)
    grid = _build_slice_grid(case, mesh_si, eta, res, ev.slice_margin)
    do_streams = bool(plots.get("streamlines", True) if streamlines is None else streamlines)
    stream_density = float(plots.get("streamline_density", 0.7))
    cmap = str(plots.get("cmap", "viridis"))
    dcmap = str(plots.get("diverging_cmap", "RdBu_r"))

    logger.info(
        "Field-slice GIF: %d checkpoints, eta=%.2f, grid %dx%d, streamlines=%s",
        len(timeline),
        eta,
        grid["nx"],
        grid["nz"],
        do_streams,
    )

    frames_data: List[Dict[str, np.ndarray]] = []
    labels: List[str] = []
    for stage, step, path in timeline:
        meta = load_checkpoint(flow_net, path, map_location=device)
        flow_net.eval()
        real_step = meta.get("step", step)
        stage_lbl = meta.get("stage") or stage or "final"
        pred = evaluator.predict_si(grid["pts"], gradients=False)
        frame: Dict[str, np.ndarray] = {}
        for key in _PANEL_KEYS:
            arr = pred[key].astype(np.float64).copy()
            arr[~grid["in_fluid"]] = np.nan
            frame[key] = arr.reshape(grid["nx"], grid["nz"])
        frames_data.append(frame)
        labels.append(f"{stage_lbl}  step {real_step}")
        logger.info("Frame %d/%d: %s (%s)", len(frames_data), len(timeline), labels[-1], path.name)

    stacks = {k: np.stack([f[k] for f in frames_data], axis=0) for k in _PANEL_KEYS}
    if not np.isfinite(stacks["p"]).any():
        raise RuntimeError("All pressure values are NaN — cannot build GIF")
    limits = _panel_limits(stacks, auto=False)
    logger.info(
        "GIF colour limits (frozen): p=[%.0f, %.0f] Pa, |u|/u=[%.0f, %.0f] m/s, w=[%.0f, %.0f] m/s",
        limits["p"][0],
        limits["p"][1],
        limits["u"][0],
        limits["u"][1],
        limits["w"][0],
        limits["w"][1],
    )

    images: List[Image.Image] = []
    for frame, label in zip(frames_data, labels):
        title = (
            f"Przekrój η = {eta:.2f} (y = {grid['y_station']:.3f} m)  —  "
            f"{label}  |  {paths.root.name}"
        )
        images.append(
            _render_field_slice_frame(
                frame,
                grid,
                limits,
                title=title,
                cmap=cmap,
                dcmap=dcmap,
                streamlines=do_streams,
                streamline_density=stream_density,
                dpi=dpi,
            )
        )

    w = max(im.size[0] for im in images)
    h = max(im.size[1] for im in images)
    normalized = []
    for im in images:
        canvas = Image.new("RGB", (w, h), (255, 255, 255))
        canvas.paste(im, (0, 0))
        normalized.append(canvas)

    out_dir = paths.eval_dir("eval_final") / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"field_slice_evolution_eta{eta:.2f}.gif"
    duration_ms = max(int(1000.0 / max(float(fps), 0.1)), 50)
    normalized[0].save(
        out_path,
        save_all=True,
        append_images=normalized[1:],
        duration=duration_ms,
        loop=0,
        optimize=False,
    )
    logger.info("Wrote %s (%d frames, %.1f fps)", out_path, len(normalized), fps)
    return out_path


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="GIF of full field-slice (p, |u|, u, w) evolution over checkpoints"
    )
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--eta", type=float, default=0.50)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--fps", type=float, default=3.0)
    parser.add_argument("--dpi", type=int, default=110)
    parser.add_argument("--no-streamlines", action="store_true")
    parser.add_argument("--resolution", default=None, help="nx,nz (default: auto, capped for GIF)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] - %(message)s", datefmt="%H:%M:%S")
    res = None
    if args.resolution:
        parts = [int(x) for x in str(args.resolution).replace("x", ",").split(",")]
        if len(parts) != 2:
            raise SystemExit("--resolution must be nx,nz")
        res = (parts[0], parts[1])
    out = animate_pressure(
        Path(args.run_dir),
        eta=float(args.eta),
        stride=max(int(args.stride), 1),
        fps=float(args.fps),
        resolution=res,
        dpi=int(args.dpi),
        streamlines=False if args.no_streamlines else None,
    )
    print(out)


if __name__ == "__main__":
    main()
