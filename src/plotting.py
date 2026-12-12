"""Headless 2D plotting for an evaluated experiment (no ParaView needed).

Reads the files written by `evaluate.py` (`<eval_dir>/data/`) and the training
history (`<run_dir>/train/monitors`, `<run_dir>/train/tensorboard`) and writes
300 dpi PNGs to `<eval_dir>/plots/`:

    cp_sections.png, cp_sections_overlay.png     Cp(x/c) per span station (inverted y)
    field_slice_eta<..>.png                      p, |u| + streamlines, u, w with airfoil mask
    loss_history.png                             aggregated loss + per-constraint components
    forces_history.png                           CL / CD (pressure) vs. optimizer step
    residual_history.png                         mean |PDE residual| vs. step (monitors)
    debug/**                                     constraint/inferencer + sampling maps
                                                 (see src/debug_viz.py)

Usage (standalone)::

    python -m src.plotting --run-dir outputs/ag25_120cm_run_001 [--eval eval_final]
    python -m src.debug_viz --run-dir outputs/ag25_120cm_run_001
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

import matplotlib

matplotlib.use("Agg")  # must precede pyplot import: WSL2 / servers have no display
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402

from src.experiment import ExperimentPaths  # noqa: E402

logger = logging.getLogger(__name__)

DEFAULT_PLOT_CFG: Dict[str, Any] = {
    "dpi": 300,
    "cmap": "viridis",
    "diverging_cmap": "RdBu_r",
    "streamlines": True,
    "streamline_density": 0.9,
    "quiver_stride": 8,
}

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "figure.constrained_layout.use": True,
        "savefig.bbox": "tight",
    }
)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _cfg(plot_cfg: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    merged = dict(DEFAULT_PLOT_CFG)
    if plot_cfg is not None:
        merged.update({k: plot_cfg[k] for k in plot_cfg.keys()})
    return merged


def _read_csv(path: Path) -> Dict[str, np.ndarray]:
    """CSV -> dict of columns (floats where possible, else strings)."""
    with path.open(newline="") as fh:
        reader = csv.reader(fh)
        header = [h.strip().strip('"') for h in next(reader)]
        rows = [r for r in reader if r]
    cols: Dict[str, np.ndarray] = {}
    for i, name in enumerate(header):
        raw = [r[i] for r in rows]
        try:
            cols[name] = np.asarray(raw, dtype=float)
        except ValueError:
            cols[name] = np.asarray(raw, dtype=str)
    return cols


def _load_metadata(data_dir: Path) -> Dict[str, Any]:
    meta_path = data_dir / "metadata.json"
    if meta_path.is_file():
        return json.loads(meta_path.read_text())
    return {}


def _case_title(meta: Mapping[str, Any]) -> str:
    flow = meta.get("flow", {})
    ckpt = meta.get("checkpoint", {})
    parts = []
    if flow:
        parts.append(
            f"V∞ = {flow.get('V_inf_m_s', float('nan')):.1f} m/s, α = {flow.get('alpha_deg', float('nan')):.1f}°, "
            f"Re = {flow.get('Re_chord', float('nan')):.2e}"
        )
    if meta.get("initial_state"):
        parts.append("stan początkowy (step 0)")
    elif ckpt.get("step") is not None:
        parts.append(f"step {ckpt['step']}")
    if meta.get("experiment"):
        parts.append(str(meta["experiment"]))
    return " | ".join(parts)


def _save(fig: plt.Figure, path: Path, dpi: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# a) Cp(x/c)
# --------------------------------------------------------------------------- #
def plot_cp_sections(data_dir: Path, plots_dir: Path, cfg: Mapping[str, Any], meta: Mapping[str, Any]) -> List[Path]:
    path = data_dir / "cp_sections.csv"
    if not path.is_file():
        logger.warning("cp_sections.csv not found in %s", data_dir)
        return []
    cols = _read_csv(path)
    etas = sorted(set(np.round(cols["eta"], 4).tolist()))
    if not etas:
        return []
    dpi = int(cfg["dpi"])
    written: List[Path] = []
    subtitle = _case_title(meta)

    # one panel per station
    ncols = 2 if len(etas) > 1 else 1
    nrows = int(np.ceil(len(etas) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.3 * nrows), squeeze=False, sharey=True)
    for ax in axes.ravel()[len(etas):]:
        ax.set_visible(False)
    for ax, eta in zip(axes.ravel(), etas):
        sel = np.isclose(cols["eta"], eta)
        for side, style, label in (("upper", "-", "górna / upper"), ("lower", "--", "dolna / lower")):
            m = sel & (cols["surface"] == side)
            if not m.any():
                continue
            order = np.argsort(cols["x_c"][m])
            ax.plot(cols["x_c"][m][order], cols["Cp"][m][order], style, lw=1.4, label=label)
        cp = cols["Cp"][sel]
        if cp.size:
            i_min = np.argmin(cp)
            ax.annotate(
                f"Cp,min = {cp[i_min]:.3g}",
                xy=(cols["x_c"][sel][i_min], cp[i_min]),
                xytext=(0.55, 0.9),
                textcoords="axes fraction",
                arrowprops=dict(arrowstyle="-", lw=0.6, color="0.4"),
                fontsize=8,
            )
        y_m = cols["y"][sel][0] if sel.any() else float("nan")
        ax.set_title(f"η = {eta:.2f}  (y = {y_m:.3f} m)")
        ax.set_xlabel("x / c")
        ax.set_ylabel("$C_p$")
        ax.invert_yaxis()
        ax.axhline(0.0, color="0.6", lw=0.6)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right")
    fig.suptitle(f"Rozkład współczynnika ciśnienia  —  {subtitle}", fontsize=10)
    written.append(_save(fig, plots_dir / "cp_sections.png", dpi))

    # all stations overlaid
    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    colors = plt.cm.viridis(np.linspace(0.05, 0.9, len(etas)))
    for color, eta in zip(colors, etas):
        sel = np.isclose(cols["eta"], eta)
        for side, style in (("upper", "-"), ("lower", "--")):
            m = sel & (cols["surface"] == side)
            if m.any():
                order = np.argsort(cols["x_c"][m])
                ax.plot(
                    cols["x_c"][m][order], cols["Cp"][m][order], style, color=color, lw=1.3,
                    label=f"η = {eta:.2f}" if side == "upper" else None,
                )
    ax.plot([], [], "k-", lw=1.2, label="górna / upper")
    ax.plot([], [], "k--", lw=1.2, label="dolna / lower")
    ax.invert_yaxis()
    ax.axhline(0.0, color="0.6", lw=0.6)
    ax.set_xlabel("x / c")
    ax.set_ylabel("$C_p$")
    ax.set_title(f"$C_p(x/c)$ na stacjach rozpiętości  —  {subtitle}", fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=2)
    written.append(_save(fig, plots_dir / "cp_sections_overlay.png", dpi))
    return written


# --------------------------------------------------------------------------- #
# b) field maps on a span-wise slice
# --------------------------------------------------------------------------- #
def _draw_airfoil(ax: plt.Axes, slc: Mapping[str, np.ndarray], chord: float, x_le: float) -> None:
    ax_x, ax_z = slc.get("airfoil_x"), slc.get("airfoil_z")
    if ax_x is None or ax_x.size < 3:
        return
    ax.fill((ax_x - x_le) / chord, ax_z / chord, color="0.2", zorder=5, lw=0)
    ax.plot((ax_x - x_le) / chord, ax_z / chord, color="k", lw=0.6, zorder=6)


def _field_panel(
    ax: plt.Axes,
    xc: np.ndarray,
    zc: np.ndarray,
    field: np.ndarray,
    title: str,
    cmap: str,
    diverging: bool = False,
    levels: int = 40,
) -> Any:
    finite = np.isfinite(field)
    if not finite.any():
        ax.set_title(title + " (no data)")
        return None
    vmin, vmax = np.nanpercentile(field, 0.5), np.nanpercentile(field, 99.5)
    if diverging:
        lim = max(abs(vmin), abs(vmax), 1e-12)
        norm = TwoSlopeNorm(vmin=-lim, vcenter=0.0, vmax=lim)
        cs = ax.contourf(xc, zc, np.ma.masked_invalid(field), levels=np.linspace(-lim, lim, levels), cmap=cmap, norm=norm, extend="both")
    else:
        if np.isclose(vmin, vmax):
            vmin, vmax = vmin - 1e-6, vmax + 1e-6
        cs = ax.contourf(xc, zc, np.ma.masked_invalid(field), levels=np.linspace(vmin, vmax, levels), cmap=cmap, extend="both")
    ax.set_title(title)
    ax.set_xlabel("x / c")
    ax.set_ylabel("z / c")
    ax.set_aspect("equal")
    return cs


def plot_field_slice(npz_path: Path, plots_dir: Path, cfg: Mapping[str, Any], meta: Mapping[str, Any]) -> Optional[Path]:
    slc = dict(np.load(npz_path))
    chord = float(slc["chord"])
    x_le = float(slc.get("x_le", 0.0))
    eta = float(slc["eta"])
    X, Z = slc["X"], slc["Z"]
    xc, zc = (X - x_le) / chord, Z / chord  # (nx, nz), ij indexing
    dpi = int(cfg["dpi"])
    cmap, dcmap = str(cfg["cmap"]), str(cfg["diverging_cmap"])

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2))
    panels = [
        (axes[0, 0], slc["p"], "Ciśnienie statyczne p [Pa]", cmap, False),
        (axes[0, 1], slc["velocity_magnitude"], "|u| [m/s] + linie prądu", cmap, False),
        (axes[1, 0], slc["u"], "u (strumieniowa) [m/s]", cmap, False),
        (axes[1, 1], slc["w"], "w (pionowa) [m/s]", dcmap, True),
    ]
    for ax, field, title, cm, div in panels:
        cs = _field_panel(ax, xc, zc, field, title, cm, diverging=div)
        if cs is not None:
            fig.colorbar(cs, ax=ax, shrink=0.85, pad=0.02)
        _draw_airfoil(ax, slc, chord, x_le)

    # streamlines / vectors on the |u| panel (matplotlib expects (nz, nx) with xy indexing)
    ax = axes[0, 1]
    x1d, z1d = xc[:, 0], zc[0, :]
    U, W = np.ma.masked_invalid(slc["u"].T), np.ma.masked_invalid(slc["w"].T)
    try:
        if bool(cfg["streamlines"]):
            ax.streamplot(
                x1d, z1d, U, W,
                density=float(cfg["streamline_density"]), color="k", linewidth=0.45, arrowsize=0.6, zorder=4,
            )
        else:
            s = max(int(cfg["quiver_stride"]), 1)
            ax.quiver(
                xc[::s, ::s], zc[::s, ::s], slc["u"][::s, ::s], slc["w"][::s, ::s],
                color="k", scale=None, width=0.0025, zorder=4,
            )
    except Exception as exc:  # streamplot is picky about grids; never fail the whole figure
        logger.warning("Streamlines skipped for %s: %s", npz_path.name, exc)
    ax.set_xlim(x1d.min(), x1d.max())
    ax.set_ylim(z1d.min(), z1d.max())

    y_m = float(slc.get("y_station", np.nan))
    fig.suptitle(f"Przekrój η = {eta:.2f} (y = {y_m:.3f} m)  —  {_case_title(meta)}", fontsize=10)
    return _save(fig, plots_dir / f"field_slice_eta{eta:.2f}.png", dpi)


# --------------------------------------------------------------------------- #
# c) training history
# --------------------------------------------------------------------------- #
def _monitor_series(monitors_dir: Path, name: str) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    path = monitors_dir / f"{name}.csv"
    if not path.is_file():
        return None
    cols = _read_csv(path)
    keys = list(cols.keys())
    if len(keys) < 2:
        return None
    step, value = cols[keys[0]], cols[keys[1]]
    order = np.argsort(step)
    return step[order], value[order]


def _find_monitor_dirs(paths: ExperimentPaths) -> List[Path]:
    """train/monitors plus curriculum stage folders train/<stage>/monitors."""
    found = [paths.monitors] if paths.monitors.is_dir() else []
    for stage in sorted(paths.train.glob("stage_*/monitors")):
        found.append(stage)
    return found


def load_tensorboard_scalars(paths: ExperimentPaths) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Scalar series (step, value) from every tfevents file under train/ (incl. stages)."""
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        from tensorboard.util.tensor_util import make_ndarray
    except Exception as exc:  # pragma: no cover
        logger.warning("tensorboard not importable (%s) - loss history unavailable", exc)
        return {}
    series: Dict[str, List[Tuple[int, float]]] = {}
    event_files = sorted(paths.train.rglob("events.out.tfevents.*"))
    for ev in event_files:
        try:
            acc = EventAccumulator(str(ev), size_guidance={"scalars": 0, "tensors": 0})
            acc.Reload()
            tags = acc.Tags()
            for tag in tags.get("scalars", []):
                series.setdefault(tag, []).extend((e.step, float(e.value)) for e in acc.Scalars(tag))
            # Modulus logs with `add_scalar(..., new_style=True)` -> stored as 0-d tensors
            for tag in tags.get("tensors", []):
                for e in acc.Tensors(tag):
                    try:
                        value = float(make_ndarray(e.tensor_proto).reshape(-1)[0])
                    except (ValueError, TypeError, IndexError):
                        break  # text summaries (config dump) etc.
                    series.setdefault(tag, []).append((e.step, value))
        except Exception as exc:
            logger.warning("Could not read %s: %s", ev, exc)
    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for tag, pts in series.items():
        if not pts:
            continue
        arr = np.asarray(sorted(set(pts)), dtype=float)
        out[tag] = (arr[:, 0], arr[:, 1])
    return out


def _write_loss_history_csv(series: Mapping[str, Tuple[np.ndarray, np.ndarray]], path: Path) -> None:
    loss_tags = [t for t in series if t.startswith("Train/loss_")]
    if not loss_tags:
        return
    steps = sorted(set(np.concatenate([series[t][0] for t in loss_tags]).tolist()))
    table = {t: dict(zip(series[t][0].tolist(), series[t][1].tolist())) for t in loss_tags}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["step"] + [t.replace("Train/", "") for t in loss_tags])
        for s in steps:
            w.writerow([int(s)] + [f"{table[t].get(s, float('nan')):.8e}" for t in loss_tags])


def plot_training_history(paths: ExperimentPaths, plots_dir: Path, cfg: Mapping[str, Any], meta: Mapping[str, Any]) -> List[Path]:
    dpi = int(cfg["dpi"])
    written: List[Path] = []
    subtitle = _case_title(meta)

    # --- losses from TensorBoard --------------------------------------------
    series = load_tensorboard_scalars(paths)
    if series:
        _write_loss_history_csv(series, paths.monitors / "loss_history.csv")
    loss_tags = sorted(t for t in series if t.startswith("Train/loss_") and t != "Train/loss_aggregated")
    if "Train/loss_aggregated" in series or loss_tags:
        fig, ax = plt.subplots(figsize=(7.0, 4.2))
        if "Train/loss_aggregated" in series:
            s, v = series["Train/loss_aggregated"]
            ax.plot(s, v, color="k", lw=1.6, label="loss (suma)")
        for tag in loss_tags:
            s, v = series[tag]
            ax.plot(s, v, lw=0.9, alpha=0.85, label=tag.replace("Train/loss_", ""))
        ax.set_yscale("log")
        ax.set_xlabel("krok optymalizacji")
        ax.set_ylabel("funkcja strat")
        ax.set_title(f"Historia zbieżności  —  {subtitle}", fontsize=9)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(ncol=2, fontsize=7)
        written.append(_save(fig, plots_dir / "loss_history.png", dpi))
    else:
        logger.warning("No loss scalars found under %s", paths.train)

    # --- forces / residuals from monitors -----------------------------------
    monitor_dirs = _find_monitor_dirs(paths)

    def gather(name: str) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        chunks = [m for m in (_monitor_series(d, name) for d in monitor_dirs) if m is not None]
        if not chunks:
            return None
        step = np.concatenate([c[0] for c in chunks])
        val = np.concatenate([c[1] for c in chunks])
        order = np.argsort(step, kind="stable")
        return step[order], val[order]

    cl, cd = gather("CL_pressure"), gather("CD_pressure")
    if cl is not None or cd is not None:
        fig, ax1 = plt.subplots(figsize=(7.0, 4.0))
        lines = []
        if cl is not None:
            lines += ax1.plot(cl[0], cl[1], "o-", color="C0", ms=3, lw=1.2, label="$C_L$ (ciśnieniowy)")
            ax1.set_ylabel("$C_L$", color="C0")
        ax1.set_xlabel("krok optymalizacji")
        if cd is not None:
            ax2 = ax1.twinx()
            lines += ax2.plot(cd[0], cd[1], "s--", color="C3", ms=3, lw=1.2, label="$C_D$ (ciśnieniowy)")
            ax2.set_ylabel("$C_D$", color="C3")
        ax1.grid(True, alpha=0.3)
        ax1.legend(lines, [l.get_label() for l in lines], loc="best")
        ax1.set_title(f"Historia współczynników sił  —  {subtitle}", fontsize=9)
        written.append(_save(fig, plots_dir / "forces_history.png", dpi))

    residual_names = ["mean_abs_continuity", "mean_abs_momentum_x", "mean_abs_momentum_y", "mean_abs_momentum_z"]
    residuals = {n: gather(n) for n in residual_names}
    if any(v is not None for v in residuals.values()):
        fig, ax = plt.subplots(figsize=(7.0, 4.0))
        for name, ser in residuals.items():
            if ser is not None:
                ax.plot(ser[0], ser[1], "o-", ms=3, lw=1.1, label=name.replace("mean_abs_", "|") + "|")
        ax.set_yscale("log")
        ax.set_xlabel("krok optymalizacji")
        ax.set_ylabel("średnia |residuum| (jedn. bezwymiarowe)")
        ax.set_title(f"Residua równań N-S (monitor near-field)  —  {subtitle}", fontsize=9)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
        written.append(_save(fig, plots_dir / "residual_history.png", dpi))
    return written


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def generate_all(eval_dir: Path, paths: ExperimentPaths, plot_cfg: Optional[Mapping[str, Any]] = None) -> List[Path]:
    """Create every plot for `<eval_dir>` (data in eval_dir/data, output in eval_dir/plots)."""
    cfg = _cfg(plot_cfg)
    data_dir, plots_dir = Path(eval_dir) / "data", Path(eval_dir) / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    meta = _load_metadata(data_dir)
    written: List[Path] = []

    written += plot_cp_sections(data_dir, plots_dir, cfg, meta)
    for npz in sorted(data_dir.glob("field_slice_eta*.npz")):
        try:
            out = plot_field_slice(npz, plots_dir, cfg, meta)
            if out is not None:
                written.append(out)
        except Exception as exc:
            logger.exception("Field plot failed for %s: %s", npz.name, exc)
    written += plot_training_history(paths, plots_dir, cfg, meta)

    # Constraint / inferencer dumps + sampling-batch maps (src/debug_viz.py)
    try:
        from src.debug_viz import generate_debug_visualisations

        written += generate_debug_visualisations(eval_dir, paths, plot_cfg)
    except Exception as exc:
        logger.exception("Debug visualisations failed: %s", exc)

    for p in written:
        logger.info("plot: %s", p)
    return written


def _latest_eval_dir(paths: ExperimentPaths) -> Path:
    candidates = [p for p in paths.evaluate.glob("eval_*") if p.is_dir()]
    if not candidates:
        raise FileNotFoundError(f"No evaluate/eval_* folder in {paths.root}; run evaluate.py first")
    return max(candidates, key=lambda p: p.stat().st_mtime)


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Generate PNG plots for an evaluated experiment")
    parser.add_argument("--run-dir", required=True, help="experiment folder, e.g. outputs/ag25_120cm_run_001")
    parser.add_argument("--eval", default=None, help="evaluate/<tag> to plot (default: most recent)")
    parser.add_argument("--dpi", type=int, default=None)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] - %(message)s", datefmt="%H:%M:%S")
    paths = ExperimentPaths.from_run_dir(args.run_dir)
    eval_dir = paths.eval_dir(args.eval) if args.eval else _latest_eval_dir(paths)
    plot_cfg = {"dpi": args.dpi} if args.dpi else None
    written = generate_all(eval_dir, paths, plot_cfg)
    print(f"{len(written)} plots written to {eval_dir / 'plots'}")


if __name__ == "__main__":
    main()
