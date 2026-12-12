"""Extended debug visualisations for PINN training dumps.

Reads Modulus constraint / inferencer `.vtp` dumps under `train/` (including
curriculum `stage_*/` folders) and writes PNGs into `<eval_dir>/plots/debug/`.

Produced figures
----------------
sampling/
  batch_xz.png          mid-span (x–z) view of one dumped sampling batch
  batch_xy.png          plan (x–y) view of the same points
  regions_legend.txt    physical condition met in each sampling region
constraints/<name>.png  per-file field / residual scatter for every .vtp
inferencers/<name>.png  mid-span slice / wing surface from inferencer dumps
diagnostics/
  residual_vs_sdf.png   |PDE residual| vs wall distance
  residual_hist.png     residual magnitude histograms
  bc_errors.png         Dirichlet BC error distributions
  noslip_check.png      |u| on the wing surface samples
  inlet_outlet_u.png    streamwise velocity at inlet vs outlet (mass hint)

The folder name ``inferencers`` is Modulus' spelling; older notes sometimes say
"interferences" — both path names are accepted when scanning.
"""

from __future__ import annotations

import json
import logging
import textwrap
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

from src.experiment import ExperimentPaths  # noqa: E402

logger = logging.getLogger(__name__)

# Physical condition enforced by each constraint name (Modulus dump stem).
REGION_PHYSICS: Dict[str, str] = {
    "inlet": (
        "Inlet plane x = x_min: Dirichlet free-stream velocity "
        "u* = (cos α, 0, sin α). Sets the oncoming flow; pressure free."
    ),
    "outlet": (
        "Outlet plane x = x_max: reference pressure p* = 0 (gauge). "
        "Fixes the additive pressure level used by Cp; velocity free."
    ),
    "wing_no_slip": (
        "Wing surface: no-slip u* = v* = w* = 0. "
        "Viscous wall condition; the source of the boundary layer / stagnation."
    ),
    "walls_freestream": (
        "Tunnel far-field walls (z_min/z_max, tip y_max): Dirichlet free-stream "
        "velocity (same as inlet). Soft far-field when the box is not huge."
    ),
    "walls_slip": (
        "Tunnel walls: slip / impermeability n·u* = 0. "
        "No penetration, free tangential slip (inviscid wall)."
    ),
    "symmetry": (
        "Symmetry plane y = 0 (half model): v* = 0, ∂u*/∂y = 0, ∂w*/∂y = 0. "
        "Enforces mirror flow across the mid-span plane."
    ),
    "interior": (
        "Far-field fluid volume: steady incompressible Navier–Stokes residuals "
        "→ 0 (continuity + momentum_x/y/z). Collocation PDE loss."
    ),
    "interior_near_field": (
        "Near-wing PDE collocation (box AABB or smooth SDF-weighted sampling): "
        "same residuals as interior, usually with a larger loss weight "
        "(interior_near_multiplier). Concentrates points where gradients are steep."
    ),
    "wing_slip": (
        "Wing surface impermeability n·u*=0 (homotopy stage before no-slip)."
    ),
    "freestream_volume": (
        "Temporary volume Dirichlet u*=u*_inf used to escape the stagnant-slab minimum."
    ),
    "integral_continuity": (
        "Cross-sections x = const: integrated volume flux n·u equals the inlet "
        "flux. Global mass conservation (counters systematic drainage)."
    ),
}

REGION_COLORS: Dict[str, str] = {
    "inlet": "#1f77b4",
    "outlet": "#ff7f0e",
    "wing_no_slip": "#d62728",
    "wing_slip": "#e377c2",
    "walls_freestream": "#2ca02c",
    "walls_slip": "#2ca02c",
    "symmetry": "#9467bd",
    "interior": "#7f7f7f",
    "interior_near_field": "#17becf",
    "freestream_volume": "#bcbd22",
    "integral_continuity": "#8c564b",
}

DEFAULT_CFG: Dict[str, Any] = {
    "dpi": 200,
    "enabled": True,
    "example_annotate": True,
    "max_points_per_cloud": 8000,
    "slice_y_tol": 0.35,  # chords: keep points near mid-span for x–z view
}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _cfg(plot_cfg: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    merged = dict(DEFAULT_CFG)
    if plot_cfg is not None:
        debug = plot_cfg.get("debug") if hasattr(plot_cfg, "get") else None
        if debug is None and "debug_viz" in plot_cfg:
            debug = plot_cfg.get("debug_viz")
        if isinstance(debug, Mapping):
            merged.update({k: debug[k] for k in debug.keys()})
        for key in ("dpi",):
            if key in plot_cfg:
                merged[key] = plot_cfg[key]
    return merged


def _save(fig: plt.Figure, path: Path, dpi: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def _region_key(stem: str) -> str:
    if stem in REGION_PHYSICS:
        return stem
    if stem.startswith("walls_"):
        return stem if stem in REGION_PHYSICS else "walls_freestream"
    return stem


def _color(stem: str) -> str:
    return REGION_COLORS.get(_region_key(stem), "#333333")


def load_vtp(path: Path) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Return (N,3) points and flat point-data arrays from a Modulus .vtp dump."""
    import pyvista as pv

    mesh = pv.read(str(path))
    pts = np.asarray(mesh.points, dtype=np.float64)
    arrays: Dict[str, np.ndarray] = {}
    for name in mesh.point_data.keys():
        arr = np.asarray(mesh.point_data[name])
        if arr.ndim > 1:
            arr = arr.reshape(arr.shape[0], -1)
            if arr.shape[1] == 1:
                arr = arr[:, 0]
            else:
                # keep vector components as separate scalars when useful
                for i, suffix in enumerate("xyz"[: arr.shape[1]]):
                    arrays[f"{name}_{suffix}"] = arr[:, i].astype(np.float64)
                continue
        arrays[str(name)] = arr.astype(np.float64).reshape(-1)
    return pts, arrays


def _subsample(pts: np.ndarray, arrays: Dict[str, np.ndarray], n_max: int, rng: np.random.Generator) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    if pts.shape[0] <= n_max:
        return pts, arrays
    idx = rng.choice(pts.shape[0], n_max, replace=False)
    return pts[idx], {k: v[idx] if v.shape[0] == pts.shape[0] else v for k, v in arrays.items()}


def find_dump_roots(paths: ExperimentPaths) -> List[Tuple[str, Path]]:
    """`(label, train_subdir)` pairs that contain constraints/ and/or inferencers/.

    Plain `ExperimentSolver` writes into `train/{constraints,inferencers}/`.
    `ExperimentSequentialSolver` (curriculum / local_minima_escape) writes into
    per-stage folders such as `train/wing_flow/`, `train/escape_wing_slip/`,
    `train/stage_02_nu_x1/` — not only the legacy `stage_*` glob.
    """
    roots: List[Tuple[str, Path]] = []
    train = paths.train
    if not train.is_dir():
        return roots

    skip = {"checkpoints", "monitors", "tensorboard"}

    def has_dumps(folder: Path) -> bool:
        return any((folder / name).is_dir() for name in ("constraints", "inferencers", "interferences"))

    if has_dumps(train):
        roots.append(("train", train))

    stages = [
        child
        for child in sorted(train.iterdir())
        if child.is_dir() and child.name not in skip and has_dumps(child)
    ]
    if not stages:
        return roots

    def preferred_stage(candidates: List[Path]) -> Path:
        by_name = {p.name: p for p in candidates}
        if "wing_flow" in by_name:
            return by_name["wing_flow"]
        curriculum = sorted(p for p in candidates if p.name.startswith("stage_"))
        if curriculum:
            return curriculum[-1]
        return max(candidates, key=lambda p: p.stat().st_mtime)

    # When dumps live only under stage dirs, also expose the final stage as
    # label "train" so plots land in plots/debug/latest/ (same as single-domain runs).
    if not roots:
        roots.append(("train", preferred_stage(stages)))
    for stage in stages:
        roots.append((stage.name, stage))
    return roots


def _dump_dir(root: Path, kind: str) -> Optional[Path]:
    """Resolve constraints / inferencers (also accept 'interferences' typo)."""
    if kind == "constraints":
        p = root / "constraints"
        return p if p.is_dir() else None
    for name in ("inferencers", "interferences"):
        p = root / name
        if p.is_dir():
            return p
    return None


def _tunnel_bounds_from_points(clouds: Mapping[str, np.ndarray]) -> Tuple[float, float, float, float, float, float]:
    pts = np.concatenate([p for p in clouds.values() if p.size], axis=0)
    return float(pts[:, 0].min()), float(pts[:, 0].max()), float(pts[:, 1].min()), float(pts[:, 1].max()), float(pts[:, 2].min()), float(pts[:, 2].max())


def _airfoil_box(wing_pts: Optional[np.ndarray]) -> Optional[Tuple[float, float, float, float]]:
    if wing_pts is None or wing_pts.size == 0:
        return None
    return float(wing_pts[:, 0].min()), float(wing_pts[:, 0].max()), float(wing_pts[:, 2].min()), float(wing_pts[:, 2].max())


# --------------------------------------------------------------------------- #
# Physics legend
# --------------------------------------------------------------------------- #
def write_regions_legend(path: Path, present: Sequence[str]) -> Path:
    lines = [
        "Physical conditions enforced in each sampling / constraint region",
        "================================================================",
        "",
        "Coordinates are solver units (non-dimensional when nondim.enabled):",
        "  x streamwise (chord), y spanwise, z vertical.",
        "",
    ]
    for stem in present:
        key = _region_key(stem)
        desc = REGION_PHYSICS.get(key, "See train.py constraint registration.")
        lines.append(f"[{stem}]")
        lines.append(textwrap.fill(desc, width=92, subsequent_indent="  "))
        lines.append("")
    # always document integral even if not dumped as pointwise vtp
    if "integral_continuity" not in present:
        lines.append("[integral_continuity] (IntegralBoundaryConstraint; may not appear as a .vtp cloud)")
        lines.append(textwrap.fill(REGION_PHYSICS["integral_continuity"], width=92, subsequent_indent="  "))
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))
    return path


# --------------------------------------------------------------------------- #
# Sampling batch overview (2D tunnel slices)
# --------------------------------------------------------------------------- #
def plot_sampling_batch(
    clouds: Mapping[str, np.ndarray],
    out_dir: Path,
    cfg: Mapping[str, Any],
    title_suffix: str = "",
) -> List[Path]:
    """Colour-coded collocation / BC points on x–z and x–y tunnel slices."""
    if not clouds:
        return []
    dpi = int(cfg["dpi"])
    written: List[Path] = []
    x0, x1, y0, y1, z0, z1 = _tunnel_bounds_from_points(clouds)
    wing = clouds.get("wing_no_slip")
    y_mid = 0.5 * (y0 + y1)
    y_tol = float(cfg["slice_y_tol"])

    def draw_regions_xz(ax: plt.Axes) -> None:
        ax.add_patch(
            Rectangle((x0, z0), x1 - x0, z1 - z0, fill=False, ec="0.2", lw=1.2, label="tunnel")
        )
        # inlet / outlet strips
        ax.axvline(x0, color=_color("inlet"), lw=2.0, alpha=0.8)
        ax.axvline(x1, color=_color("outlet"), lw=2.0, alpha=0.8)
        ax.axhline(z0, color=_color("walls_freestream"), lw=1.2, alpha=0.7, ls="--")
        ax.axhline(z1, color=_color("walls_freestream"), lw=1.2, alpha=0.7, ls="--")
        near = clouds.get("interior_near_field")
        if near is not None and near.size:
            # Box mode fills a tight AABB; SDF mode spreads with a smooth density
            # gradient — only draw a hard rectangle when the cloud is compact.
            nx0, nx1 = near[:, 0].min(), near[:, 0].max()
            nz0, nz1 = near[:, 2].min(), near[:, 2].max()
            span_x, span_z = nx1 - nx0, nz1 - nz0
            tunnel_diag = max(x1 - x0, z1 - z0)
            compact = span_x < 0.55 * tunnel_diag and span_z < 0.55 * tunnel_diag
            if compact:
                ax.add_patch(
                    FancyBboxPatch(
                        (nx0, nz0),
                        span_x,
                        span_z,
                        boxstyle="round,pad=0.02",
                        fill=True,
                        facecolor=_color("interior_near_field"),
                        edgecolor=_color("interior_near_field"),
                        alpha=0.12,
                        lw=1.0,
                        label="near-field box",
                    )
                )
            else:
                ax.plot(
                    [nx0, nx1, nx1, nx0, nx0],
                    [nz0, nz0, nz1, nz1, nz0],
                    color=_color("interior_near_field"),
                    lw=0.8,
                    ls=":",
                    alpha=0.7,
                    label="near-field SDF extent",
                )
        box = _airfoil_box(wing)
        if box is not None:
            bx0, bx1, bz0, bz1 = box
            ax.add_patch(
                Rectangle((bx0, bz0), bx1 - bx0, bz1 - bz0, fill=True, fc="0.15", ec="k", lw=0.8, alpha=0.85, label="wing bbox")
            )

    def annotate_example(ax: plt.Axes, pts: np.ndarray, stem: str, xy_idx: Tuple[int, int]) -> None:
        if not bool(cfg.get("example_annotate", True)) or pts.size == 0:
            return
        i = int(np.argmin((pts[:, xy_idx[0]] - pts[:, xy_idx[0]].mean()) ** 2 + (pts[:, xy_idx[1]] - pts[:, xy_idx[1]].mean()) ** 2))
        x, y = pts[i, xy_idx[0]], pts[i, xy_idx[1]]
        key = _region_key(stem)
        short = REGION_PHYSICS.get(key, stem).split(":")[0]
        ax.scatter([x], [y], s=55, c=_color(stem), edgecolors="k", linewidths=0.8, zorder=6)
        ax.annotate(
            f"sample: {stem}\n{short}",
            xy=(x, y),
            xytext=(0.02, 0.98),
            textcoords=ax.transAxes,
            fontsize=7,
            va="top",
            ha="left",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.5", alpha=0.9),
            arrowprops=dict(arrowstyle="->", color="0.3", lw=0.8),
        )

    # ---- x–z (side) view near mid-span ------------------------------------ #
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    legend_handles: List[Any] = []
    example_stem = "interior_near_field" if "interior_near_field" in clouds else next(iter(clouds))
    for stem, pts in clouds.items():
        if pts.size == 0:
            continue
        if stem in ("interior", "interior_near_field"):
            sel = np.abs(pts[:, 1] - y_mid) <= y_tol
            show = pts[sel] if sel.any() else pts[:: max(1, len(pts) // 2000)]
        else:
            # boundaries: project all (planes are thin); walls/symmetry still informative in projection
            show = pts
        if show.shape[0] == 0:
            continue
        alpha = 0.25 if stem.startswith("interior") else 0.55
        size = 4 if stem.startswith("interior") else 10
        ax.scatter(show[:, 0], show[:, 2], s=size, c=_color(stem), alpha=alpha, linewidths=0, rasterized=True)
        legend_handles.append(Line2D([0], [0], marker="o", color="w", markerfacecolor=_color(stem), markersize=7, label=f"{stem} (n={pts.shape[0]})"))
    draw_regions_xz(ax)
    if example_stem in clouds:
        pts_ex = clouds[example_stem]
        sel = np.abs(pts_ex[:, 1] - y_mid) <= y_tol
        annotate_example(ax, pts_ex[sel] if sel.any() else pts_ex, example_stem, (0, 2))
    ax.set_aspect("equal")
    ax.set_xlabel("x (solver / chords)")
    ax.set_ylabel("z (solver / chords)")
    ax.set_title(f"Sampling batch — tunnel slice x–z (near mid-span){title_suffix}")
    ax.grid(True, alpha=0.25)
    ax.legend(handles=legend_handles, loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=7)
    # physics callouts
    callouts = [
        (0.01, 0.5, "INLET\nu = u_∞", _color("inlet")),
        (0.99, 0.5, "OUTLET\np* = 0", _color("outlet")),
        (0.5, 0.02, "wall BC", _color("walls_freestream")),
        (0.5, 0.98, "wall BC", _color("walls_freestream")),
    ]
    for xa, ya, text, col in callouts:
        ax.text(
            xa, ya, text, transform=ax.transAxes, color=col, fontsize=7, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=col, alpha=0.85),
        )
    written.append(_save(fig, out_dir / "batch_xz.png", dpi))

    # ---- x–y (plan) view -------------------------------------------------- #
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    legend_handles = []
    for stem, pts in clouds.items():
        if pts.size == 0:
            continue
        alpha = 0.22 if stem.startswith("interior") else 0.55
        size = 3 if stem.startswith("interior") else 9
        ax.scatter(pts[:, 0], pts[:, 1], s=size, c=_color(stem), alpha=alpha, linewidths=0, rasterized=True)
        legend_handles.append(Line2D([0], [0], marker="o", color="w", markerfacecolor=_color(stem), markersize=7, label=stem))
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="0.2", lw=1.2))
    ax.axvline(x0, color=_color("inlet"), lw=2.0, alpha=0.8)
    ax.axvline(x1, color=_color("outlet"), lw=2.0, alpha=0.8)
    if "symmetry" in clouds or y0 <= 1e-6:
        ax.axhline(0.0, color=_color("symmetry"), lw=1.5, ls="--", alpha=0.8)
    if wing is not None and wing.size:
        ax.add_patch(
            Rectangle(
                (float(wing[:, 0].min()), float(wing[:, 1].min())),
                float(np.ptp(wing[:, 0])),
                float(np.ptp(wing[:, 1])),
                fill=True,
                fc="0.15",
                ec="k",
                alpha=0.85,
                lw=0.8,
            )
        )
    if example_stem in clouds:
        annotate_example(ax, clouds[example_stem], example_stem, (0, 1))
    ax.set_aspect("equal")
    ax.set_xlabel("x (solver / chords)")
    ax.set_ylabel("y (solver / chords)")
    ax.set_title(f"Sampling batch — plan view x–y{title_suffix}")
    ax.grid(True, alpha=0.25)
    ax.legend(handles=legend_handles, loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=7)
    written.append(_save(fig, out_dir / "batch_xy.png", dpi))
    return written


# --------------------------------------------------------------------------- #
# Per-constraint / per-inferencer dumps
# --------------------------------------------------------------------------- #
def _preferred_scalar(stem: str, arrays: Mapping[str, np.ndarray]) -> Tuple[str, np.ndarray]:
    """Pick a debug-relevant scalar for colouring a point cloud."""
    candidates: List[str]
    if stem.startswith("interior"):
        candidates = ["continuity", "momentum_x", "momentum_y", "momentum_z", "sdf", "p", "u"]
    elif stem == "outlet":
        candidates = ["p", "pred_p", "u"]
    elif stem in ("inlet", "walls_freestream", "walls_slip", "wing_no_slip"):
        candidates = ["u", "pred_u", "v", "w", "p"]
    elif stem == "symmetry":
        candidates = ["v", "u__y", "w__y", "u"]
    else:
        candidates = ["u", "p", "v", "w"]
    for name in candidates:
        if name in arrays:
            return name, arrays[name]
    # fallback: first scalar
    for name, arr in arrays.items():
        if arr.ndim == 1 and arr.shape[0] > 0:
            return name, arr
    return "index", np.arange(1.0)


def _bc_error(stem: str, arrays: Mapping[str, np.ndarray]) -> Optional[Tuple[str, np.ndarray]]:
    """|pred - true| when Modulus dumped both."""
    for base in ("u", "v", "w", "p", "continuity", "momentum_x", "momentum_y", "momentum_z", "normal_dot_vel", "u__y", "w__y"):
        pred_k, true_k = f"pred_{base}", f"true_{base}"
        if pred_k in arrays and true_k in arrays:
            err = np.abs(arrays[pred_k] - arrays[true_k])
            return f"|{base}_pred - {base}_true|", err
        if base in arrays and true_k in arrays:
            err = np.abs(arrays[base] - arrays[true_k])
            return f"|{base} - true_{base}|", err
    if stem.startswith("interior"):
        parts = [np.abs(arrays[k]) for k in ("continuity", "momentum_x", "momentum_y", "momentum_z") if k in arrays]
        if parts:
            stacked = np.stack(parts, axis=0)
            return "max |PDE residual|", np.max(stacked, axis=0)
    return None


def plot_constraint_vtp(path: Path, out_path: Path, cfg: Mapping[str, Any], title_suffix: str = "") -> Optional[Path]:
    try:
        pts, arrays = load_vtp(path)
    except Exception as exc:
        logger.warning("Could not read %s: %s", path, exc)
        return None
    if pts.shape[0] == 0:
        return None
    rng = np.random.default_rng(0)
    pts, arrays = _subsample(pts, arrays, int(cfg["max_points_per_cloud"]), rng)
    stem = path.stem
    scalar_name, scalar = _preferred_scalar(stem, arrays)
    err = _bc_error(stem, arrays)
    dpi = int(cfg["dpi"])

    fig, axes = plt.subplots(1, 2 if err else 1, figsize=(12.0 if err else 7.0, 4.6), squeeze=False)
    ax = axes[0, 0]
    sc = ax.scatter(pts[:, 0], pts[:, 2], c=scalar, s=8, cmap="viridis", alpha=0.85, linewidths=0, rasterized=True)
    fig.colorbar(sc, ax=ax, shrink=0.85, pad=0.02, label=scalar_name)
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("z")
    ax.set_title(f"{stem}: {scalar_name}{title_suffix}")
    ax.grid(True, alpha=0.25)
    physics = REGION_PHYSICS.get(_region_key(stem), "")
    if physics:
        ax.text(
            0.01, 0.01, textwrap.fill(physics, 55), transform=ax.transAxes, fontsize=6.5,
            va="bottom", ha="left", bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.6", alpha=0.9),
        )

    if err is not None:
        ax2 = axes[0, 1]
        ename, earr = err
        sc2 = ax2.scatter(pts[:, 0], pts[:, 2], c=earr, s=8, cmap="magma", alpha=0.85, linewidths=0, rasterized=True)
        fig.colorbar(sc2, ax=ax2, shrink=0.85, pad=0.02, label=ename)
        ax2.set_aspect("equal")
        ax2.set_xlabel("x")
        ax2.set_ylabel("z")
        ax2.set_title(f"{stem}: {ename}")
        ax2.grid(True, alpha=0.25)
        ax2.text(
            0.01, 0.99, f"mean={earr.mean():.3e}\nmax={earr.max():.3e}",
            transform=ax2.transAxes, fontsize=8, va="top",
            bbox=dict(boxstyle="round", fc="white", ec="0.5", alpha=0.9),
        )
    return _save(fig, out_path, dpi)


def plot_inferencer_vtp(path: Path, out_path: Path, cfg: Mapping[str, Any], title_suffix: str = "") -> Optional[Path]:
    try:
        pts, arrays = load_vtp(path)
    except Exception as exc:
        logger.warning("Could not read %s: %s", path, exc)
        return None
    if pts.shape[0] == 0:
        return None
    rng = np.random.default_rng(1)
    pts, arrays = _subsample(pts, arrays, int(cfg["max_points_per_cloud"]), rng)
    dpi = int(cfg["dpi"])
    stem = path.stem

    # mid-span slice: nearly constant y → plot x–z with u,p
    y_span = float(pts[:, 1].ptp()) if pts.shape[0] else 0.0
    is_slice = y_span < 1e-3 * max(pts[:, 0].ptp(), 1.0) or "slice" in stem.lower()

    if is_slice:
        fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8))
        for ax, key, cmap in ((axes[0], "u", "viridis"), (axes[1], "p", "RdBu_r")):
            if key not in arrays:
                # try velocity magnitude
                if key == "u" and all(c in arrays for c in "uvw"):
                    field = np.sqrt(arrays["u"] ** 2 + arrays["v"] ** 2 + arrays["w"] ** 2)
                    label = "|u|"
                else:
                    ax.set_visible(False)
                    continue
            else:
                field, label = arrays[key], key
            sc = ax.scatter(pts[:, 0], pts[:, 2], c=field, s=6, cmap=cmap, alpha=0.9, linewidths=0, rasterized=True)
            fig.colorbar(sc, ax=ax, shrink=0.85, pad=0.02, label=label)
            ax.set_aspect("equal")
            ax.set_xlabel("x")
            ax.set_ylabel("z")
            ax.set_title(f"inferencer {stem}: {label}{title_suffix}")
            ax.grid(True, alpha=0.25)
        return _save(fig, out_path, dpi)

    # wing surface / other clouds
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))
    speed = None
    if all(c in arrays for c in "uvw"):
        speed = np.sqrt(arrays["u"] ** 2 + arrays["v"] ** 2 + arrays["w"] ** 2)
    for ax, field, label, cmap in (
        (axes[0], arrays.get("p"), "p", "RdBu_r"),
        (axes[1], speed, "|u| (no-slip check)", "magma"),
    ):
        if field is None:
            ax.set_visible(False)
            continue
        sc = ax.scatter(pts[:, 0], pts[:, 1], c=field, s=8, cmap=cmap, alpha=0.9, linewidths=0, rasterized=True)
        fig.colorbar(sc, ax=ax, shrink=0.85, pad=0.02, label=label)
        ax.set_aspect("equal")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title(f"inferencer {stem}: {label}{title_suffix}")
        ax.grid(True, alpha=0.25)
        if label.startswith("|u|"):
            ax.text(
                0.01, 0.99, f"max |u| = {float(np.max(field)):.3e}",
                transform=ax.transAxes, fontsize=8, va="top",
                bbox=dict(boxstyle="round", fc="white", ec="0.5"),
            )
    return _save(fig, out_path, dpi)


# --------------------------------------------------------------------------- #
# Diagnostics across constraints
# --------------------------------------------------------------------------- #
def plot_diagnostics(
    loaded: Mapping[str, Tuple[np.ndarray, Dict[str, np.ndarray]]],
    out_dir: Path,
    cfg: Mapping[str, Any],
    title_suffix: str = "",
) -> List[Path]:
    dpi = int(cfg["dpi"])
    written: List[Path] = []

    # residual vs sdf
    res_pts = []
    for stem in ("interior", "interior_near_field"):
        if stem not in loaded:
            continue
        pts, arrays = loaded[stem]
        if "sdf" not in arrays:
            continue
        for key in ("continuity", "momentum_x", "momentum_y", "momentum_z"):
            if key in arrays:
                res_pts.append((arrays["sdf"], np.abs(arrays[key]), f"{stem}:{key}"))
    if res_pts:
        fig, ax = plt.subplots(figsize=(7.2, 4.4))
        for sdf, mag, label in res_pts:
            order = np.argsort(sdf)
            # running median in sdf bins for readability
            n_bins = 40
            edges = np.linspace(sdf.min(), max(sdf.max(), sdf.min() + 1e-6), n_bins + 1)
            centers, med = [], []
            for i in range(n_bins):
                m = (sdf >= edges[i]) & (sdf < edges[i + 1])
                if m.any():
                    centers.append(0.5 * (edges[i] + edges[i + 1]))
                    med.append(np.median(mag[m]))
            ax.plot(centers, med, lw=1.3, label=label)
        ax.set_yscale("log")
        ax.set_xlabel("sdf (wall distance, solver units)")
        ax.set_ylabel("median |residual|")
        ax.set_title(f"PDE residual vs distance to wall{title_suffix}")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=7, ncol=2)
        written.append(_save(fig, out_dir / "residual_vs_sdf.png", dpi))

    # residual histograms
    hist_data = []
    for stem in ("interior", "interior_near_field"):
        if stem not in loaded:
            continue
        _, arrays = loaded[stem]
        for key in ("continuity", "momentum_x", "momentum_y", "momentum_z"):
            if key in arrays:
                hist_data.append((np.abs(arrays[key]), f"{stem}\n{key}"))
    if hist_data:
        fig, axes = plt.subplots(2, 2, figsize=(9.5, 6.5))
        for ax, (data, label) in zip(axes.ravel(), hist_data[:4]):
            ax.hist(data, bins=40, color="#4c72b0", alpha=0.85)
            ax.set_yscale("log")
            ax.set_title(label, fontsize=9)
            ax.set_xlabel("|residual|")
            ax.grid(True, alpha=0.3)
        for ax in axes.ravel()[len(hist_data):]:
            ax.set_visible(False)
        fig.suptitle(f"PDE residual magnitudes{title_suffix}")
        written.append(_save(fig, out_dir / "residual_hist.png", dpi))

    # BC errors
    bc_series: List[Tuple[str, np.ndarray]] = []
    for stem, (_, arrays) in loaded.items():
        err = _bc_error(stem, arrays)
        if err is not None and not stem.startswith("interior"):
            bc_series.append((f"{stem}\n{err[0]}", err[1]))
    if bc_series:
        n = len(bc_series)
        ncols = min(3, n)
        nrows = int(np.ceil(n / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(4.0 * ncols, 3.0 * nrows), squeeze=False)
        for ax, (label, data) in zip(axes.ravel(), bc_series):
            ax.hist(data, bins=40, color="#c44e52", alpha=0.85)
            ax.set_yscale("log")
            ax.set_title(label, fontsize=8)
            ax.set_xlabel("error")
            ax.grid(True, alpha=0.3)
        for ax in axes.ravel()[n:]:
            ax.set_visible(False)
        fig.suptitle(f"Boundary-condition errors on dumped batch{title_suffix}")
        written.append(_save(fig, out_dir / "bc_errors.png", dpi))

    # no-slip check
    if "wing_no_slip" in loaded:
        _, arrays = loaded["wing_no_slip"]
        if all(k in arrays for k in "uvw"):
            speed = np.sqrt(arrays["u"] ** 2 + arrays["v"] ** 2 + arrays["w"] ** 2)
            fig, ax = plt.subplots(figsize=(6.5, 4.0))
            ax.hist(speed, bins=50, color="#d62728", alpha=0.85)
            ax.set_xlabel("|u*| on wing samples")
            ax.set_ylabel("count")
            ax.set_title(f"No-slip check (should peak at 0){title_suffix}")
            ax.axvline(speed.mean(), color="k", ls="--", lw=1, label=f"mean={speed.mean():.3e}")
            ax.legend()
            ax.grid(True, alpha=0.3)
            written.append(_save(fig, out_dir / "noslip_check.png", dpi))

    # inlet vs outlet streamwise velocity
    if "inlet" in loaded and "outlet" in loaded:
        u_in = loaded["inlet"][1].get("u")
        u_out = loaded["outlet"][1].get("u")
        if u_in is not None and u_out is not None:
            fig, ax = plt.subplots(figsize=(6.8, 4.0))
            ax.hist(u_in, bins=40, alpha=0.65, label=f"inlet u (mean={u_in.mean():.3f})", color=_color("inlet"))
            ax.hist(u_out, bins=40, alpha=0.65, label=f"outlet u (mean={u_out.mean():.3f})", color=_color("outlet"))
            ax.set_xlabel("u* (streamwise)")
            ax.set_ylabel("count")
            ax.set_title(f"Inlet vs outlet streamwise velocity{title_suffix}")
            ax.legend()
            ax.grid(True, alpha=0.3)
            written.append(_save(fig, out_dir / "inlet_outlet_u.png", dpi))

    # point-count bar chart
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    names = list(loaded.keys())
    counts = [loaded[n][0].shape[0] for n in names]
    ax.barh(names, counts, color=[_color(n) for n in names])
    ax.set_xlabel("points in dumped batch")
    ax.set_title(f"Sampling batch sizes{title_suffix}")
    ax.grid(True, axis="x", alpha=0.3)
    written.append(_save(fig, out_dir / "batch_sizes.png", dpi))
    return written


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def generate_debug_visualisations(
    eval_dir: Path,
    paths: ExperimentPaths,
    plot_cfg: Optional[Mapping[str, Any]] = None,
) -> List[Path]:
    """Create debug plots under `<eval_dir>/plots/debug/` from train dumps."""
    cfg = _cfg(plot_cfg)
    if not bool(cfg.get("enabled", True)):
        logger.info("debug_viz disabled")
        return []

    debug_root = Path(eval_dir) / "plots" / "debug"
    debug_root.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []
    dump_roots = find_dump_roots(paths)
    if not dump_roots:
        logger.warning("No constraints/inferencers dumps under %s", paths.train)
        return written

    for label, root in dump_roots:
        suffix = "" if label == "train" else f"  [{label}]"
        tag = "latest" if label == "train" else label
        out_base = debug_root / tag
        cons_dir = _dump_dir(root, "constraints")
        inf_dir = _dump_dir(root, "inferencers")

        clouds: Dict[str, np.ndarray] = {}
        loaded: Dict[str, Tuple[np.ndarray, Dict[str, np.ndarray]]] = {}
        if cons_dir is not None:
            c_out = out_base / "constraints"
            for vtp in sorted(cons_dir.glob("*.vtp")):
                try:
                    pts, arrays = load_vtp(vtp)
                except Exception as exc:
                    logger.warning("Skip %s: %s", vtp, exc)
                    continue
                clouds[vtp.stem] = pts
                loaded[vtp.stem] = (pts, arrays)
                out = plot_constraint_vtp(vtp, c_out / f"{vtp.stem}.png", cfg, title_suffix=suffix)
                if out is not None:
                    written.append(out)

        if clouds:
            samp_dir = out_base / "sampling"
            written += plot_sampling_batch(clouds, samp_dir, cfg, title_suffix=suffix)
            written.append(write_regions_legend(samp_dir / "regions_legend.txt", sorted(clouds)))
            written += plot_diagnostics(loaded, out_base / "diagnostics", cfg, title_suffix=suffix)

        if inf_dir is not None:
            i_out = out_base / "inferencers"
            for vtp in sorted(inf_dir.glob("*.vtp")):
                out = plot_inferencer_vtp(vtp, i_out / f"{vtp.stem}.png", cfg, title_suffix=suffix)
                if out is not None:
                    written.append(out)

        # index json for quick browsing
        index = {
            "source": str(root),
            "constraints": sorted(clouds.keys()),
            "inferencers": sorted(p.stem for p in inf_dir.glob("*.vtp")) if inf_dir else [],
            "physics": {k: REGION_PHYSICS.get(_region_key(k), "") for k in clouds},
        }
        idx_path = out_base / "index.json"
        idx_path.write_text(json.dumps(index, indent=2))
        written.append(idx_path)

    for p in written:
        logger.info("debug plot: %s", p)
    return written


def main(argv: Optional[Sequence[str]] = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Debug visualisations from constraint/inferencer dumps")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--eval", default=None, help="evaluate/<tag> (default: create plots under evaluate/debug_only)")
    parser.add_argument("--dpi", type=int, default=200)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] - %(message)s", datefmt="%H:%M:%S")
    paths = ExperimentPaths.from_run_dir(args.run_dir)
    if args.eval:
        eval_dir = paths.eval_dir(args.eval)
    else:
        # prefer newest eval_* if present, else a dedicated folder
        cands = [p for p in paths.evaluate.glob("eval_*") if p.is_dir()] if paths.evaluate.is_dir() else []
        eval_dir = max(cands, key=lambda p: p.stat().st_mtime) if cands else paths.eval_dir("debug_only")
    written = generate_debug_visualisations(eval_dir, paths, {"dpi": args.dpi, "debug": {"enabled": True}})
    print(f"{len(written)} debug artefacts in {eval_dir / 'plots' / 'debug'}")


if __name__ == "__main__":
    main()
