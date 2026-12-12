"""Inference / post-processing of the trained wing PINN.

Writes into `<run_dir>/evaluate/<eval_tag>/` (eval_final | eval_step_XXXXXX | eval_latest):

    data/wing_surface.vtp / .csv        p [Pa], Cp, u, v, w [m/s], wall shear / Cf on the
                                        STL surface (original triangulation -> ParaView)
    data/cp_sections.csv                chordwise Cp at the requested span stations
    data/cp_section_eta<..>.csv         one file per station (upper / lower flagged)
    data/field_slice_eta<..>.vtp/.csv   velocity + pressure on a span-wise slice (fluid points)
    data/field_slice_eta<..>.npz        the same slice as a structured grid (for plotting)
    data/forces.json                    CL, CD, CY (pressure + viscous) and reference data
    data/metadata.json                  date, checkpoint/step, flow conditions, scales
    plots/*.png                         src/plotting.py output (when custom.evaluate.auto_plot)
    plots/debug/**                      constraint/inferencer dumps + sampling maps (src/debug_viz.py)

Usage
-----
    python evaluate.py                                   # latest outputs/<stl>_run_<nr>, final_model.pt
    python evaluate.py run_dir=outputs/ag25_120cm_run_001 checkpoint=checkpoints/step_030000.pt
    python evaluate.py run_dir=outputs/ag25_120cm_run_001 auto_plot=false
    python evaluate.py run_dir=outputs/... initial_state=true   # also plot step-0 network -> eval_initial/
"""

from __future__ import annotations

import csv
import datetime as _dt
import json
import logging
import math
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pyvista as pv
import torch
import trimesh
from matplotlib.path import Path as MplPath
from omegaconf import DictConfig, OmegaConf

import src.experiment  # noqa: F401  (registers the `experiment_dir` resolver before Hydra runs)
import modulus.sym
from modulus.sym.graph import Graph
from modulus.sym.hydra import ModulusConfig
from modulus.sym.key import Key
from modulus.sym.node import Node

from src.case import WingCase, build_case
from src.experiment import ExperimentPaths, eval_tag_for, load_checkpoint, peek_checkpoint_meta, resolve_checkpoint
from src.logging_utils import log_field_diagnostics, setup_run_logging
from src.model import (
    INPUT_KEYS,
    WallDistanceNet,
    apply_freestream_init_bias,
    fit_wall_distance,
    hard_no_slip_enabled,
    make_flow_network,
    make_nodes,
    network_output_shift,
    set_hard_no_slip_enforced,
)

logger = logging.getLogger(__name__)

VELOCITY = ("u", "v", "w")
GRADIENT_KEYS = [f"{c}__{d}" for c in VELOCITY for d in ("x", "y", "z")]
# gradient components that change sign under the y -> -y mirror
_ODD_UNDER_Y_MIRROR = {"v", "u__y", "w__y", "v__x", "v__z"}


# --------------------------------------------------------------------------- #
# Inference engine
# --------------------------------------------------------------------------- #
class FlowEvaluator:
    """Batched evaluation of the PINN (and its velocity gradients) on point clouds."""

    def __init__(self, nodes: List[Node], case: WingCase, batch_size: int, mirror: bool) -> None:
        self.case = case
        self.scales = case.scales
        self.batch_size = int(batch_size)
        self.mirror = bool(mirror) and case.geometry.half_model
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        base = [Key(k) for k in ("u", "v", "w", "p")]
        self.graph = Graph(nodes, INPUT_KEYS, base).to(self.device).eval()
        self.graph_grad = (
            Graph(nodes, INPUT_KEYS, base + [Key.from_str(k) for k in GRADIENT_KEYS])
            .to(self.device)
            .eval()
        )

    # -- solver-unit prediction ------------------------------------------- #
    def predict_star(self, points_star: np.ndarray, gradients: bool = False) -> Dict[str, np.ndarray]:
        pts = np.asarray(points_star, dtype=np.float64)
        sign = np.ones(pts.shape[0])
        if self.mirror:
            sign = np.where(pts[:, 1] < 0.0, -1.0, 1.0)
            pts = pts.copy()
            pts[:, 1] = np.abs(pts[:, 1])

        model = self.graph_grad if gradients else self.graph
        chunks: Dict[str, List[np.ndarray]] = {}
        for start in range(0, pts.shape[0], self.batch_size):
            batch = torch.tensor(pts[start : start + self.batch_size], dtype=torch.float32, device=self.device)
            invar = {
                name: batch[:, i : i + 1].clone().requires_grad_(gradients)
                for i, name in enumerate(("x", "y", "z"))
            }
            with torch.set_grad_enabled(gradients):
                out = model(invar)
            for k, v in out.items():
                chunks.setdefault(k, []).append(v.detach().float().cpu().numpy().reshape(-1))
        result = {k: np.concatenate(v).astype(np.float64) for k, v in chunks.items()}
        if self.mirror:
            for k in result:
                if k in _ODD_UNDER_Y_MIRROR:
                    result[k] = result[k] * sign
        return result

    # -- SI prediction ------------------------------------------------------ #
    def predict_si(self, points_m: np.ndarray, gradients: bool = False) -> Dict[str, np.ndarray]:
        """Evaluate at SI coordinates; returns SI fields plus Cp."""
        s = self.scales
        star = self.predict_star(np.asarray(points_m) / s.length, gradients=gradients)
        out: Dict[str, np.ndarray] = {
            "u": s.to_si_velocity(star["u"]),
            "v": s.to_si_velocity(star["v"]),
            "w": s.to_si_velocity(star["w"]),
            "p": s.to_si_pressure(star["p"]),
            "Cp": s.pressure_coefficient(star["p"]),
        }
        out["velocity_magnitude"] = np.sqrt(out["u"] ** 2 + out["v"] ** 2 + out["w"] ** 2)
        if gradients:
            for k in GRADIENT_KEYS:
                out[k] = s.to_si_velocity_gradient(star[k])
        return out


# --------------------------------------------------------------------------- #
# Surface quantities
# --------------------------------------------------------------------------- #
def wall_traction(fields: Dict[str, np.ndarray], normals: np.ndarray, mu: float) -> Dict[str, np.ndarray]:
    """Viscous wall traction tau = mu (grad u + grad u^T) n, tangential part, and Cf."""
    n = normals
    grad = np.stack(
        [np.stack([fields[f"{c}__{d}"] for d in ("x", "y", "z")], axis=-1) for c in VELOCITY], axis=1
    )  # (N, 3, 3) with grad[i, c, d] = d u_c / d x_d
    strain = grad + np.transpose(grad, (0, 2, 1))
    traction = mu * np.einsum("ncd,nd->nc", strain, n)
    normal_part = np.einsum("nc,nc->n", traction, n)[:, None] * n
    tangential = traction - normal_part
    return {
        "tau_x": tangential[:, 0],
        "tau_y": tangential[:, 1],
        "tau_z": tangential[:, 2],
        "tau_magnitude": np.linalg.norm(tangential, axis=1),
    }


@dataclass
class ForceCoefficients:
    CL: float
    CD: float
    CY: float
    CL_pressure: float
    CD_pressure: float
    CL_viscous: float
    CD_viscous: float
    Fx_N: float
    Fy_N: float
    Fz_N: float
    q_inf_Pa: float
    S_ref_m2: float
    alpha_deg: float


def integrate_forces(
    evaluator: FlowEvaluator, mesh_si: trimesh.Trimesh, case: WingCase
) -> ForceCoefficients:
    """Pressure + viscous force on the (full) body from face-centroid values."""
    cond = case.conditions
    centroids = np.asarray(mesh_si.triangles_center)
    normals = np.asarray(mesh_si.face_normals)
    areas = np.asarray(mesh_si.area_faces)

    fields = evaluator.predict_si(centroids, gradients=True)
    mu = cond.rho * cond.nu
    tau = wall_traction(fields, normals, mu)

    f_press = -(fields["p"][:, None] * normals * areas[:, None]).sum(axis=0)
    f_visc = (np.stack([tau["tau_x"], tau["tau_y"], tau["tau_z"]], axis=1) * areas[:, None]).sum(axis=0)
    f_total = f_press + f_visc

    ca, sa = math.cos(cond.alpha), math.sin(cond.alpha)
    q_s = cond.dynamic_pressure * case.geometry.dims.ref_area

    def lift(f: np.ndarray) -> float:
        return float((-f[0] * sa + f[2] * ca) / q_s)

    def drag(f: np.ndarray) -> float:
        return float((f[0] * ca + f[2] * sa) / q_s)

    return ForceCoefficients(
        CL=lift(f_total),
        CD=drag(f_total),
        CY=float(f_total[1] / q_s),
        CL_pressure=lift(f_press),
        CD_pressure=drag(f_press),
        CL_viscous=lift(f_visc),
        CD_viscous=drag(f_visc),
        Fx_N=float(f_total[0]),
        Fy_N=float(f_total[1]),
        Fz_N=float(f_total[2]),
        q_inf_Pa=cond.dynamic_pressure,
        S_ref_m2=case.geometry.dims.ref_area,
        alpha_deg=cond.alpha_deg,
    )


# --------------------------------------------------------------------------- #
# Writers
# --------------------------------------------------------------------------- #
def write_csv(path: Path, columns: Dict[str, np.ndarray]) -> None:
    keys = list(columns.keys())
    n = len(next(iter(columns.values())))
    with path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(keys)
        for i in range(n):
            writer.writerow([f"{float(columns[k][i]):.8e}" if not isinstance(columns[k][i], str) else columns[k][i] for k in keys])


def write_polydata(
    path: Path,
    points: np.ndarray,
    scalars: Dict[str, np.ndarray],
    faces: Optional[np.ndarray] = None,
    vectors: Optional[Dict[str, Tuple[str, str, str]]] = None,
) -> None:
    """Write a .vtp (VTK PolyData) file with point data."""
    if faces is not None:
        cells = np.hstack([np.full((faces.shape[0], 1), 3, dtype=np.int64), faces.astype(np.int64)]).ravel()
        poly = pv.PolyData(points.astype(np.float64), cells)
    else:
        poly = pv.PolyData(points.astype(np.float64))
    for k, v in scalars.items():
        poly.point_data[k] = np.asarray(v, dtype=np.float64)
    for name, comps in (vectors or {}).items():
        poly.point_data[name] = np.stack([scalars[c] for c in comps], axis=1).astype(np.float64)
    poly.save(str(path))


# --------------------------------------------------------------------------- #
# Post-processing tasks
# --------------------------------------------------------------------------- #
def _full_mesh_si(case: WingCase) -> trimesh.Trimesh:
    mesh = case.geometry.mesh.copy()
    mesh.apply_scale(case.scales.length)
    return mesh


def export_surface(
    evaluator: FlowEvaluator, mesh_si: trimesh.Trimesh, case: WingCase, out_dir: Path, mode: str, n_samples: int
) -> Dict[str, float]:
    cond = case.conditions
    if mode == "sample":
        pts, face_idx = trimesh.sample.sample_surface(mesh_si, int(n_samples))
        pts = np.asarray(pts)
        normals = np.asarray(mesh_si.face_normals[face_idx])
        faces = None
    else:
        pts = np.asarray(mesh_si.vertices)
        normals = np.asarray(mesh_si.vertex_normals)
        faces = np.asarray(mesh_si.faces)

    fields = evaluator.predict_si(pts, gradients=True)
    tau = wall_traction(fields, normals, cond.rho * cond.nu)
    q = cond.dynamic_pressure
    chord = case.geometry.dims.chord

    data: Dict[str, np.ndarray] = {
        "x": pts[:, 0],
        "y": pts[:, 1],
        "z": pts[:, 2],
        "x_c": pts[:, 0] / chord,
        "eta": 2.0 * pts[:, 1] / case.geometry.dims.span,
        "u": fields["u"],
        "v": fields["v"],
        "w": fields["w"],
        "velocity_magnitude": fields["velocity_magnitude"],
        "p": fields["p"],
        "Cp": fields["Cp"],
        "tau_x": tau["tau_x"],
        "tau_y": tau["tau_y"],
        "tau_z": tau["tau_z"],
        "Cf": tau["tau_magnitude"] / q,
        "Cf_x": tau["tau_x"] / q,
        "normal_x": normals[:, 0],
        "normal_y": normals[:, 1],
        "normal_z": normals[:, 2],
    }
    write_csv(out_dir / "wing_surface.csv", data)
    write_polydata(
        out_dir / "wing_surface.vtp",
        pts,
        {k: v for k, v in data.items() if k not in ("x", "y", "z")},
        faces=faces,
        vectors={"velocity": ("u", "v", "w"), "wall_shear": ("tau_x", "tau_y", "tau_z"), "normal": ("normal_x", "normal_y", "normal_z")},
    )
    logger.info(
        "Surface: %d points | Cp in [%.3f, %.3f] | max |u_wall| = %.3e m/s (no-slip check)",
        pts.shape[0],
        data["Cp"].min(),
        data["Cp"].max(),
        data["velocity_magnitude"].max(),
    )
    return {
        "Cp_min": float(data["Cp"].min()),
        "Cp_max": float(data["Cp"].max()),
        "max_wall_velocity_m_s": float(data["velocity_magnitude"].max()),
    }


def export_sections(
    evaluator: FlowEvaluator, mesh_si: trimesh.Trimesh, case: WingCase, out_dir: Path, stations: Sequence[float]
) -> None:
    """Chordwise Cp distributions at span stations eta = 2y/b."""
    chord = case.geometry.dims.chord
    half_span = 0.5 * case.geometry.dims.span
    combined: Dict[str, List[np.ndarray]] = {}

    for eta in stations:
        y_station = float(eta) * half_span
        segments, face_idx = trimesh.intersections.mesh_plane(
            mesh_si, plane_normal=[0.0, 1.0, 0.0], plane_origin=[0.0, y_station, 0.0], return_faces=True
        )
        if len(segments) == 0:
            logger.warning("No section found at eta=%.3f (y=%.4f m)", eta, y_station)
            continue
        pts = np.asarray(segments).reshape(-1, 3)
        normals = np.repeat(np.asarray(mesh_si.face_normals[face_idx]), 2, axis=0)
        pts, unique_idx = np.unique(np.round(pts, 9), axis=0, return_index=True)
        normals = normals[unique_idx]

        fields = evaluator.predict_si(pts, gradients=False)
        side = np.where(normals[:, 2] >= 0.0, "upper", "lower")
        # order: upper surface LE -> TE, then lower surface LE -> TE
        order = np.lexsort((pts[:, 0], side == "lower"))
        data = {
            "eta": np.full(pts.shape[0], float(eta)),
            "surface": side[order],
            "x": pts[order, 0],
            "x_c": pts[order, 0] / chord,
            "y": pts[order, 1],
            "z": pts[order, 2],
            "z_c": pts[order, 2] / chord,
            "p": fields["p"][order],
            "Cp": fields["Cp"][order],
            "u": fields["u"][order],
            "v": fields["v"][order],
            "w": fields["w"][order],
        }
        write_csv(out_dir / f"cp_section_eta{eta:.2f}.csv", data)
        for k, v in data.items():
            combined.setdefault(k, []).append(v)
        logger.info("Section eta=%.2f: %d points, Cp_min=%.3f", eta, pts.shape[0], data["Cp"].min())

    if combined:
        write_csv(out_dir / "cp_sections.csv", {k: np.concatenate(v) for k, v in combined.items()})


def export_slice(
    evaluator: FlowEvaluator,
    case: WingCase,
    mesh_si: trimesh.Trimesh,
    out_dir: Path,
    eta: float,
    resolution: Sequence[int],
    margin_chords: Sequence[float],
) -> None:
    """Structured x-z slice through the flow field at span station eta."""
    geo, s = case.geometry, case.scales
    chord = geo.dims.chord
    y_station = float(eta) * 0.5 * geo.dims.span
    wb = geo.wing_bounds  # solver units
    up, down, vert = (float(m) * chord for m in margin_chords)
    x0 = max(s.to_si_length(geo.tunnel_bounds.x_min), s.to_si_length(wb.x_min) - up)
    x1 = min(s.to_si_length(geo.tunnel_bounds.x_max), s.to_si_length(wb.x_max) + down)
    z_mid = 0.5 * (s.to_si_length(wb.z_min) + s.to_si_length(wb.z_max))
    z0 = max(s.to_si_length(geo.tunnel_bounds.z_min), z_mid - vert)
    z1 = min(s.to_si_length(geo.tunnel_bounds.z_max), z_mid + vert)

    nx, nz = int(resolution[0]), int(resolution[1])
    X, Z = np.meshgrid(np.linspace(x0, x1, nx), np.linspace(z0, z1, nz), indexing="ij")
    pts = np.stack([X.ravel(), np.full(X.size, y_station), Z.ravel()], axis=1)
    tag = f"eta{eta:.2f}"

    # Inside-airfoil mask from a closed 2D section polygon. Do NOT use geo.fluid.sdf /
    # Tessellation ray-casting on the structured (X,Z) grid: when the plane y=const
    # hits STL edges/vertices (e.g. eta=0.25 → y=0.15 m) warp/ray-cast leaks a large
    # spurious "inside" triangle aft of the TE (white NaN wedge on field plots).
    section = _section_polyline(mesh_si, y_station)
    inside_airfoil = _mask_inside_airfoil_2d(X, Z, section, eta=eta, grid_area=(x1 - x0) * (z1 - z0))
    in_fluid = ~inside_airfoil.reshape(-1)
    logger.info(
        "Slice eta=%.2f mask: matplotlib.path.Path(airfoil_poly).contains_points "
        "(NOT geo.fluid.sdf); inside_airfoil=%d / %d (%.3f%%)",
        eta,
        int(inside_airfoil.sum()),
        inside_airfoil.size,
        100.0 * float(inside_airfoil.mean()),
    )

    # structured grid (NaN inside the body) -> .npz for src/plotting.py
    fields_all = evaluator.predict_si(pts, gradients=False)
    grid: Dict[str, np.ndarray] = {"X": X, "Z": Z}
    for k in ("u", "v", "w", "p", "Cp", "velocity_magnitude"):
        arr = fields_all[k].astype(np.float64).copy()
        arr[~in_fluid] = np.nan
        grid[k] = arr.reshape(nx, nz)
    np.savez(
        out_dir / f"field_slice_{tag}.npz",
        **grid,
        airfoil_x=section[:, 0],
        airfoil_z=section[:, 1],
        y_station=np.float64(y_station),
        eta=np.float64(eta),
        chord=np.float64(chord),
        x_le=np.float64(s.to_si_length(wb.x_min)),
    )

    # point cloud of fluid points -> .csv / .vtp (ParaView, Fluent comparison)
    pts = pts[in_fluid]
    fields = {k: v[in_fluid] for k, v in fields_all.items()}
    data = {"x": pts[:, 0], "y": pts[:, 1], "z": pts[:, 2], **fields}
    write_csv(out_dir / f"field_slice_{tag}.csv", data)
    write_polydata(
        out_dir / f"field_slice_{tag}.vtp",
        pts,
        {k: v for k, v in data.items() if k not in ("x", "y", "z")},
        vectors={"velocity": ("u", "v", "w")},
    )
    logger.info("Slice eta=%.2f: %d fluid points (%dx%d grid)", eta, pts.shape[0], nx, nz)


def _section_polyline(mesh_si: trimesh.Trimesh, y_station: float, tol: float = 1e-6) -> np.ndarray:
    """Closed airfoil outline (x, z) at y = y_station, ordered around the contour.

    Retries with a tiny plane offset when the cut hits a degenerate STL edge and
    returns an open / empty section.
    """
    offsets = (0.0, tol, -tol, 5.0 * tol, -5.0 * tol)
    best = np.zeros((0, 2))
    for dy in offsets:
        y0 = float(y_station + dy)
        segments, face_idx = trimesh.intersections.mesh_plane(
            mesh_si, plane_normal=[0.0, 1.0, 0.0], plane_origin=[0.0, y0, 0.0], return_faces=True
        )
        if len(segments) == 0:
            continue
        pts = np.asarray(segments).reshape(-1, 3)[:, [0, 2]]
        normals_z = np.repeat(np.asarray(mesh_si.face_normals[face_idx])[:, 2], 2)
        pts, idx = np.unique(np.round(pts, 9), axis=0, return_index=True)
        upper = normals_z[idx] >= 0.0
        if not np.any(upper) or not np.any(~upper):
            continue
        up = pts[upper][np.argsort(pts[upper][:, 0])]
        lo = pts[~upper][np.argsort(pts[~upper][:, 0])[::-1]]
        closed = np.vstack([up, lo, up[:1]])
        if len(closed) > len(best):
            best = closed
            if dy != 0.0:
                logger.info(
                    "section polyline at y=%.6f m used offset %+g m (STL edge-safe fallback)",
                    y_station,
                    dy,
                )
        # prefer a clearly closed loop with both surfaces
        if len(up) >= 3 and len(lo) >= 3:
            return closed
    return best


def _mask_inside_airfoil_2d(
    X: np.ndarray,
    Z: np.ndarray,
    section_xz: np.ndarray,
    *,
    eta: float,
    grid_area: float,
) -> np.ndarray:
    """Boolean mask (nx, nz): True inside the airfoil polygon on the slice plane."""
    if section_xz is None or len(section_xz) < 3:
        logger.warning("eta=%.2f: empty airfoil section - no interior mask applied", eta)
        return np.zeros(X.shape, dtype=bool)
    poly = np.asarray(section_xz, dtype=np.float64)
    if not np.allclose(poly[0], poly[-1]):
        poly = np.vstack([poly, poly[:1]])
    # shoelace area of the 2D section (m^2)
    area_poly = 0.5 * float(np.abs(np.dot(poly[:-1, 0], poly[1:, 1]) - np.dot(poly[:-1, 1], poly[1:, 0])))
    path = MplPath(poly, closed=True)
    pts2 = np.column_stack([X.ravel(), Z.ravel()])
    inside = path.contains_points(pts2, radius=1e-12).reshape(X.shape)
    frac = float(inside.mean())
    # Physical airfoil section is << grid window; a huge mask is almost always a bad polygon.
    if frac > 0.05 or (grid_area > 0 and area_poly > 0.2 * grid_area):
        raise AssertionError(
            f"eta={eta:.2f}: airfoil mask covers {100*frac:.2f}% of the slice "
            f"(poly area {area_poly:.4g} m^2 vs grid {grid_area:.4g} m^2) - refusing bogus section"
        )
    logger.info(
        "eta=%.2f airfoil Path mask: %d points (%.3f%%), section area=%.4g m^2",
        eta,
        int(inside.sum()),
        100.0 * frac,
        area_poly,
    )
    return inside


def inlet_pressure_check(evaluator: FlowEvaluator, case: WingCase, n: int = 2048) -> Dict[str, float]:
    """Diagnostics on the inlet plane: mean pressure and velocity error."""
    geo, s = case.geometry, case.scales
    pts = geo.fluid.sample_boundary(n, criteria=geo.criteria.inlet)
    xyz = np.concatenate([pts["x"], pts["y"], pts["z"]], axis=1) * s.length
    fields = evaluator.predict_si(xyz)
    u_inf = np.array(case.conditions.velocity)
    err = np.sqrt(
        np.mean((fields["u"] - u_inf[0]) ** 2 + (fields["v"] - u_inf[1]) ** 2 + (fields["w"] - u_inf[2]) ** 2)
    )
    return {
        "inlet_mean_p_Pa": float(np.mean(fields["p"])),
        "inlet_mean_Cp": float(np.mean(fields["Cp"])),
        "inlet_velocity_rmse_m_s": float(err),
    }


# --------------------------------------------------------------------------- #
# Experiment / config handling
# --------------------------------------------------------------------------- #
# groups that must match the training run (geometry, scaling, network inputs)
_SNAPSHOT_GROUPS = (
    ("arch",),
    ("custom", "geometry"),
    ("custom", "fluid"),
    ("custom", "nondim"),
    ("custom", "tunnel"),
    ("custom", "network"),
    ("custom", "local_minima_escape"),
)


def apply_training_snapshot(cfg: DictConfig, paths: ExperimentPaths) -> Optional[Path]:
    """Take geometry / physics / network settings from the run's `config_snapshot.yaml`.

    This guarantees that the network is rebuilt exactly as trained (tunnel
    bounds drive the input scaling) even if `conf/config.yaml` changed since.
    Evaluation-only settings (`custom.evaluate`) stay as given on the CLI.
    """
    snap_path = paths.config_snapshot
    if not snap_path.is_file():
        logger.warning("No config_snapshot.yaml in %s - using the current conf/config.yaml", paths.root)
        return None
    snap = OmegaConf.load(snap_path)
    for group in _SNAPSHOT_GROUPS:
        node_snap, node_cfg = snap, cfg
        for key in group[:-1]:
            node_snap = node_snap.get(key) if node_snap is not None else None
            node_cfg = node_cfg.get(key)
        leaf = group[-1]
        if node_snap is not None and leaf in node_snap and node_cfg is not None and leaf in node_cfg:
            node_cfg[leaf] = OmegaConf.merge(node_cfg[leaf], node_snap[leaf])
    if "network" in cfg.custom:
        # options missing from older snapshots were not used by those runs
        snap_network = snap.custom.get("network", {}) if "custom" in snap else {}
        for key in ("freestream_offset", "hard_no_slip"):
            if key not in snap_network:
                cfg.custom.network[key] = False
        if "arch" not in snap_network:
            cfg.custom.network.arch = "fully_connected"
    logger.info("Applied training snapshot %s for groups %s", snap_path.name, [".".join(g) for g in _SNAPSHOT_GROUPS])
    return snap_path


def _cli_shortcuts(argv: List[str]) -> List[str]:
    """Allow `run_dir=...`, `checkpoint=...`, `auto_plot=...` as bare CLI keys."""
    aliases = {
        "run_dir": "custom.experiment.run_dir",
        "checkpoint": "custom.evaluate.checkpoint",
        "auto_plot": "custom.evaluate.auto_plot",
        "initial_state": "custom.evaluate.initial_state",
    }
    out = []
    for arg in argv:
        key, sep, value = arg.partition("=")
        out.append(f"{aliases[key]}={value}" if sep and key in aliases else arg)
    return out


def _escape_cfg(cfg: DictConfig) -> DictConfig:
    return cfg.custom.get("local_minima_escape") or OmegaConf.create({})


def build_initial_flow_network(cfg: DictConfig, case: WingCase):
    """Rebuild the flow network exactly as at training step 0 (before any optimiser step).

    Mirrors ``train.py``: freestream Key offset / ``init_bias`` / ``residual_shift``,
    optional hard no-slip (fitted wall-distance net), HN factor disabled when a
    freestream warmup or wing-slip homotopy would run first.
    """
    from modulus.sym.models.arch import Arch

    escape = _escape_cfg(cfg)
    fs = escape.get("freestream_start") or {}
    wh = escape.get("wing_homotopy") or {}
    fs_mode = str(fs.get("mode", "")).lower() if bool(fs.get("enabled", False)) else ""

    # Do not mutate cfg — checkpoint eval may still need freestream_offset from the snapshot.
    output_shift = network_output_shift(cfg, case.scales)
    if fs_mode == "residual_shift":
        output_shift = case.scales.inflow_star
        logger.info(
            "initial_state residual_shift: Key offset %s",
            [round(float(v), 6) for v in output_shift],
        )
    elif fs_mode == "init_bias":
        if bool(cfg.custom.network.get("freestream_offset", False)):
            logger.info("initial_state init_bias: Key freestream_offset ignored (bias alone sets u_inf)")
        output_shift = None

    input_bounds = case.geometry.tunnel_bounds if bool(cfg.custom.tunnel.normalise_network_inputs) else None
    distance_net = None
    if hard_no_slip_enabled(cfg):
        logger.info("initial_state: fitting wall-distance net (hard_no_slip)")
        distance_net = fit_wall_distance(
            case.geometry.mesh, case.geometry.tunnel_bounds, case.geometry.wing.sdf
        )

    flow_net: Arch = make_flow_network(
        cfg,
        input_bounds=input_bounds,
        output_shift=output_shift,
        distance_net=distance_net,
    )

    if hard_no_slip_enabled(cfg) and (
        fs_mode == "warmup_constraint" or bool(wh.get("enabled", False))
    ):
        set_hard_no_slip_enforced(flow_net, False)
        logger.info("initial_state: hard no-slip factor off (warmup / wing_homotopy)")

    if fs_mode == "init_bias":
        apply_freestream_init_bias(
            flow_net,
            case.scales.inflow_star,
            float(fs.get("bias_weight_scale", 0.01)),
            assume_no_output_shift=True,
        )
        logger.info("initial_state: applied init_bias (bias_weight_scale=%s)", fs.get("bias_weight_scale", 0.01))
    elif fs_mode == "warmup_constraint":
        logger.info(
            "initial_state warmup_constraint: random MLP%s (warmup has not run yet)",
            " + freestream_offset" if output_shift is not None else "",
        )
    elif not fs_mode:
        logger.info(
            "initial_state: random MLP%s",
            " + freestream_offset" if output_shift is not None else "",
        )

    return flow_net, fs_mode


def evaluate_initial_state(cfg: DictConfig, case: WingCase, paths: ExperimentPaths, ev_cfg: DictConfig) -> Path:
    """Export field_slice data + plots for the step-0 network into ``evaluate/eval_initial/``."""
    flow_net, fs_mode = build_initial_flow_network(cfg, case)
    nodes = make_nodes(flow_net, case.scales)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    flow_net.to(device).eval()

    eval_dir = paths.eval_dir("eval_initial")
    data_dir, plots_dir = eval_dir / "data", eval_dir / "plots"
    data_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    logger.info("initial_state -> %s (freestream_start.mode=%r)", eval_dir, fs_mode or None)

    evaluator = FlowEvaluator(
        nodes, case, batch_size=int(ev_cfg.batch_size), mirror=bool(ev_cfg.get("mirror_half_model", True))
    )
    mesh_si = _full_mesh_si(case)
    stations = [float(e) for e in ev_cfg.span_stations]
    for eta in stations:
        export_slice(evaluator, case, mesh_si, data_dir, eta, ev_cfg.slice_resolution, ev_cfg.slice_margin)

    meta = {
        "evaluated_at": _dt.datetime.now().isoformat(timespec="seconds"),
        "experiment": paths.root.name,
        "run_dir": str(paths.root),
        "initial_state": True,
        "freestream_start_mode": fs_mode or None,
        "checkpoint": {"path": None, "step": 0, "stage": "initial"},
        "flow": {
            "V_inf_m_s": case.conditions.V_inf,
            "alpha_deg": case.conditions.alpha_deg,
            "Re_chord": case.reynolds,
            "u_inf_m_s": list(case.conditions.velocity),
        },
        "evaluate_config": OmegaConf.to_container(ev_cfg, resolve=True),
    }
    (data_dir / "metadata.json").write_text(json.dumps(meta, indent=2, default=str))

    if bool(ev_cfg.get("auto_plot", True)):
        try:
            from src.plotting import DEFAULT_PLOT_CFG, plot_field_slice

            pcfg = dict(DEFAULT_PLOT_CFG)
            plots_cfg = ev_cfg.get("plots", None)
            if plots_cfg is not None:
                pcfg.update({k: plots_cfg[k] for k in plots_cfg.keys()})
            written = []
            for npz in sorted(data_dir.glob("field_slice_eta*.npz")):
                out = plot_field_slice(npz, plots_dir, pcfg, meta)
                if out is not None:
                    written.append(out)
                    logger.info("initial_state plot: %s", out.relative_to(paths.root))
            logger.info("initial_state: %d field_slice plot(s) in %s", len(written), plots_dir)
        except Exception as exc:
            logger.exception("initial_state plot generation failed: %s", exc)

    return eval_dir


def write_metadata(
    path: Path,
    cfg: DictConfig,
    case: WingCase,
    paths: ExperimentPaths,
    checkpoint: Path,
    ckpt_meta: Dict[str, Any],
    snapshot: Optional[Path],
    forces: ForceCoefficients,
    surface_stats: Dict[str, float],
    inlet: Dict[str, float],
) -> None:
    cond, scales, geo = case.conditions, case.scales, case.geometry
    metadata = {
        "evaluated_at": _dt.datetime.now().isoformat(timespec="seconds"),
        "experiment": paths.root.name,
        "run_dir": str(paths.root),
        "checkpoint": {
            "path": str(checkpoint),
            "step": ckpt_meta.get("step"),
            "saved_at": ckpt_meta.get("saved_at"),
            "stage": ckpt_meta.get("stage"),
        },
        "config_snapshot": str(snapshot) if snapshot else None,
        "geometry": {
            "stl_path": str(cfg.custom.geometry.stl_path),
            "source": geo.source,
            "chord_m": geo.dims.chord,
            "span_m": geo.dims.span,
            "ref_area_m2": geo.dims.ref_area,
            "half_model": geo.half_model,
            "mirror_half_model": bool(cfg.custom.evaluate.get("mirror_half_model", True)),
        },
        "flow": {
            "V_inf_m_s": cond.V_inf,
            "alpha_deg": cond.alpha_deg,
            "rho_kg_m3": cond.rho,
            "nu_m2_s": cond.nu,
            "Re_chord": case.reynolds,
            "q_inf_Pa": cond.dynamic_pressure,
            "u_inf_m_s": list(cond.velocity),
        },
        "scales": {
            "nondimensional": scales.is_nondimensional,
            "length_m": scales.length,
            "velocity_m_s": scales.velocity,
            "pressure_Pa": scales.pressure,
            "nu_star": scales.nu_star,
            "rho_star": scales.rho_star,
        },
        "network": OmegaConf.to_container(cfg.arch.fully_connected, resolve=True),
        "forces": asdict(forces),
        "surface": surface_stats,
        "inlet": inlet,
        "evaluate_config": OmegaConf.to_container(cfg.custom.evaluate, resolve=True),
    }
    path.write_text(json.dumps(metadata, indent=2, default=str))


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
@modulus.sym.main(config_path="conf", config_name="config")
def run(cfg: ModulusConfig) -> None:
    paths = ExperimentPaths.from_run_dir(os.getcwd())  # Hydra chdir'ed into the experiment folder
    setup_run_logging(paths.root / "evaluate.log")
    snapshot = apply_training_snapshot(cfg, paths)
    ev_cfg = cfg.custom.evaluate

    case = build_case(cfg)
    if bool(ev_cfg.get("initial_state", False)):
        evaluate_initial_state(cfg, case, paths, ev_cfg)

    checkpoint = resolve_checkpoint(paths, ev_cfg.get("checkpoint", None))
    input_bounds = case.geometry.tunnel_bounds if bool(cfg.custom.tunnel.normalise_network_inputs) else None

    # Key freestream offset resolution:
    # - residual_shift_active=True  → force Key offset from inflow_star (timed/permanent residual_shift)
    # - residual_shift_active=False → NOT "disable offset". After a completed fold train.py also sets
    #   freestream_offset=false in config_snapshot; permanent freestream_offset runs still store
    #   residual_shift_active=False, so we must honour custom.network.freestream_offset from the snapshot.
    peek = peek_checkpoint_meta(checkpoint)
    if bool(peek.get("residual_shift_active", False)):
        inflow = peek.get("inflow_star") or case.scales.inflow_star
        output_shift = [float(v) for v in inflow]
        logger.info(
            "Checkpoint residual_shift_active=true — rebuilding with Key offset %s",
            [round(v, 6) for v in output_shift],
        )
    else:
        output_shift = network_output_shift(cfg, case.scales)
        if output_shift is not None:
            logger.info(
                "Key freestream_offset from config_snapshot (residual_shift_active=%s): %s",
                peek.get("residual_shift_active", "absent"),
                [round(float(v), 6) for v in output_shift],
            )
        else:
            logger.info(
                "No Key freestream offset (freestream_offset=false, residual_shift_active=%s)",
                peek.get("residual_shift_active", "absent"),
            )

    distance_net = WallDistanceNet(case.geometry.tunnel_bounds) if hard_no_slip_enabled(cfg) else None
    flow_net = make_flow_network(
        cfg,
        input_bounds=input_bounds,
        output_shift=output_shift,
        distance_net=distance_net,
    )
    nodes = make_nodes(flow_net, case.scales)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_meta = load_checkpoint(flow_net, checkpoint, map_location=device)
    flow_net.to(device).eval()
    step = ckpt_meta.get("step")
    tag = eval_tag_for(checkpoint, step)
    eval_dir = paths.eval_dir(tag)
    data_dir, plots_dir = eval_dir / "data", eval_dir / "plots"
    data_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Experiment %s | checkpoint %s (step %s) -> %s", paths.root.name, checkpoint.name, step, eval_dir)
    log_field_diagnostics(flow_net, case, f"evaluate {checkpoint.name}")

    evaluator = FlowEvaluator(
        nodes, case, batch_size=int(ev_cfg.batch_size), mirror=bool(ev_cfg.get("mirror_half_model", True))
    )
    mesh_si = _full_mesh_si(case)

    surface_stats = export_surface(
        evaluator, mesh_si, case, data_dir, mode=str(ev_cfg.surface_mode), n_samples=int(ev_cfg.n_surface_samples)
    )
    stations = [float(e) for e in ev_cfg.span_stations]
    export_sections(evaluator, mesh_si, case, data_dir, stations)
    for eta in stations:
        export_slice(evaluator, case, mesh_si, data_dir, eta, ev_cfg.slice_resolution, ev_cfg.slice_margin)

    forces = integrate_forces(evaluator, mesh_si, case)
    inlet = inlet_pressure_check(evaluator, case)
    logger.info(
        "Forces: CL=%.4f (p %.4f, visc %.4f)  CD=%.5f (p %.5f, visc %.5f)  CY=%.5f",
        forces.CL, forces.CL_pressure, forces.CL_viscous, forces.CD, forces.CD_pressure, forces.CD_viscous, forces.CY,
    )
    logger.info("Inlet check: %s", inlet)

    (data_dir / "forces.json").write_text(json.dumps(asdict(forces), indent=2))
    write_metadata(
        data_dir / "metadata.json", cfg, case, paths, checkpoint, ckpt_meta, snapshot, forces, surface_stats, inlet
    )
    logger.info("Results written to %s", data_dir)

    if bool(ev_cfg.get("auto_plot", True)):
        try:
            from src.plotting import generate_all

            written = generate_all(eval_dir, paths, plot_cfg=ev_cfg.get("plots", None))
            logger.info("Plots written to %s (%d files)", plots_dir, len(written))
        except Exception as exc:  # plotting must never break the evaluation
            logger.exception("Plot generation failed: %s", exc)


if __name__ == "__main__":
    sys.argv = _cli_shortcuts(sys.argv)
    run()
