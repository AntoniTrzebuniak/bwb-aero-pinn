"""2D test: AG25 section (STL sliced at mid-span) in a 2D virtual tunnel.

Same building blocks as the 3D case (physics scales, area normalisation of the
constraints, free-stream offset, integral continuity, experiment folders) with
2D incompressible Navier-Stokes. After training the run is evaluated against an
inviscid Hess-Smith panel solution of the same section (src/panel.py).

Usage
-----
    python train_2d.py                                              # Re_c ~ 189
    python train_2d.py custom.fluid.nu=1.48e-5 custom.curriculum.enabled=true
    python train_2d.py custom.network.arch=fourier
    python train_2d.py custom.evaluate.only=true custom.experiment.resume=true \
        custom.experiment.resume_dir=outputs/ag25_section_2d_run_001
"""

from __future__ import annotations

import datetime as _dt
import json
import logging
import math
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import sympy as sp
import torch
import trimesh
from omegaconf import DictConfig, OmegaConf

import src.experiment  # noqa: F401  (registers the `experiment_dir` resolver before Hydra runs)
import modulus.sym
from modulus.sym.domain import Domain
from modulus.sym.domain.constraint import (
    IntegralBoundaryConstraint,
    PointwiseBoundaryConstraint,
    PointwiseConstraint,
    PointwiseInteriorConstraint,
)
from modulus.sym.eq.pdes.basic import NormalDotVec
from modulus.sym.eq.pdes.navier_stokes import NavierStokes
from modulus.sym.geometry import Geometry
from modulus.sym.geometry.primitives_2d import Line, Polygon, Rectangle
from modulus.sym.graph import Graph
from modulus.sym.hydra import ModulusConfig, to_absolute_path
from modulus.sym.key import Key
from modulus.sym.models.activation import Activation
from modulus.sym.models.arch import Arch
from modulus.sym.models.fourier_net import FourierNetArch
from modulus.sym.models.fully_connected import FullyConnectedArch
from modulus.sym.node import Node
from modulus.sym.solver import Solver

import train as T  # reuse: area normalisation, batch sizes, graceful stop, milestone solvers
from src.experiment import ExperimentPaths, load_checkpoint, write_config_snapshot
from src.geometry import load_wing_mesh, measure_wing
from src.panel import solve_panels
from src.physics import FlowConditions, FlowScales

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Geometry
# --------------------------------------------------------------------------- #
def extract_section(mesh_si: trimesh.Trimesh, y_station: float, chord: float) -> Tuple[np.ndarray, np.ndarray]:
    """Upper / lower surface (x, z) of the slice y = y_station in chord units, both sorted LE -> TE."""
    segments, faces = trimesh.intersections.mesh_plane(
        mesh_si, plane_normal=[0, 1, 0], plane_origin=[0, y_station, 0], return_faces=True
    )
    pts = np.asarray(segments).reshape(-1, 3)[:, [0, 2]]
    nz = np.repeat(np.asarray(mesh_si.face_normals[faces])[:, 2], 2)
    pts, idx = np.unique(np.round(pts, 9), axis=0, return_index=True)
    is_upper = nz[idx] >= 0.0
    x_le = pts[:, 0].min()
    pts = (pts - np.array([x_le, 0.0])) / chord
    upper = pts[is_upper][np.argsort(pts[is_upper][:, 0])]
    lower = pts[~is_upper][np.argsort(pts[~is_upper][:, 0])]
    return upper, lower


def ccw_polygon(upper: np.ndarray, lower: np.ndarray, tol: float = 1e-7) -> np.ndarray:
    """Counter-clockwise outline: lower LE -> TE, then upper TE -> LE (no repeated vertex)."""
    pts = np.vstack([lower, upper[::-1]])
    keep = [0]
    for i in range(1, len(pts)):
        if np.linalg.norm(pts[i] - pts[keep[-1]]) > tol:
            keep.append(i)
    pts = pts[keep]
    if np.linalg.norm(pts[0] - pts[-1]) <= tol:
        pts = pts[:-1]
    area = 0.5 * np.sum(pts[:, 0] * np.roll(pts[:, 1], -1) - np.roll(pts[:, 0], -1) * pts[:, 1])
    if area < 0:
        pts = pts[::-1]
    return pts


def clockwise_from_te(poly_ccw: np.ndarray) -> np.ndarray:
    """Panel-method node order: TE -> lower -> LE -> upper -> TE (closed)."""
    cw = poly_ccw[::-1]
    i_te = int(np.argmax(cw[:, 0] - 1e-3 * cw[:, 1]))  # TE (lowest point at max x)
    cw = np.roll(cw, -i_te, axis=0)
    return np.vstack([cw, cw[:1]])


class Case2D:
    def __init__(self, cfg: DictConfig) -> None:
        custom = cfg.custom
        mesh_si, _ = load_wing_mesh(custom.geometry, Path(to_absolute_path(str(custom.geometry.stl_path))))
        dims = measure_wing(mesh_si)
        self.conditions = FlowConditions.from_config(custom.fluid)
        self.scales = FlowScales.build(self.conditions, custom.nondim, chord=dims.chord, span=dims.span)
        self.chord_m = dims.chord
        y_station = float(custom.geometry.section_eta) * 0.5 * dims.span
        self.upper, self.lower = extract_section(mesh_si, y_station, dims.chord)
        self.poly = ccw_polygon(self.upper, self.lower)
        self.airfoil = Polygon([tuple(map(float, p)) for p in self.poly])
        t = custom.tunnel
        self.x_min, self.x_max = -float(t.upstream), 1.0 + float(t.downstream)
        self.y_min, self.y_max = -float(t.vertical), float(t.vertical)
        self.tunnel = Rectangle((self.x_min, self.y_min), (self.x_max, self.y_max))
        self.fluid: Geometry = self.tunnel - self.airfoil
        nf = custom.sampling.near_field
        y_lo, y_hi = float(self.poly[:, 1].min()), float(self.poly[:, 1].max())
        self.near_bounds = {
            sp.Symbol("x"): (-float(nf.upstream), 1.0 + float(nf.downstream)),
            sp.Symbol("y"): (y_lo - float(nf.vertical), y_hi + float(nf.vertical)),
        }
        a = self.conditions.alpha
        self.inflow = (math.cos(a), math.sin(a))  # u*, v* (2D: y is the vertical axis)
        self.reynolds = self.conditions.reynolds(dims.chord)
        thickness = (self.upper[:, 1].max() - self.lower[:, 1].min())
        logger.info(
            "2D section at y=%.3f m: %d vertices, t/c=%.4f | tunnel x[%.1f, %.1f] y[%.1f, %.1f] | Re_c=%.4g, nu*=%.4e",
            y_station, len(self.poly), thickness, self.x_min, self.x_max, self.y_min, self.y_max,
            self.reynolds, self.scales.nu_star,
        )


# --------------------------------------------------------------------------- #
# Network and constraints
# --------------------------------------------------------------------------- #
class WallDistanceNet2D(torch.nn.Module):
    """Frozen MLP for signed distance to the airfoil (positive in the fluid)."""

    def __init__(self, x_min: float, x_max: float, y_min: float, y_max: float,
                 width: int = 64, depth: int = 4, clip: float = 0.5) -> None:
        super().__init__()
        cx, cy = 0.5 * (x_min + x_max), 0.5 * (y_min + y_max)
        hx, hy = max(0.5 * (x_max - x_min), 1e-6), max(0.5 * (y_max - y_min), 1e-6)
        self.register_buffer("center", torch.tensor([cx, cy], dtype=torch.float32))
        self.register_buffer("half_extent", torch.tensor([hx, hy], dtype=torch.float32))
        self.register_buffer("clip_val", torch.tensor(float(clip)))
        layers: List[torch.nn.Module] = []
        n_in = 2
        for _ in range(depth):
            layers += [torch.nn.Linear(n_in, width), torch.nn.SiLU()]
            n_in = width
        layers.append(torch.nn.Linear(n_in, 1))
        self.net = torch.nn.Sequential(*layers)

    def forward(self, xy: torch.Tensor) -> torch.Tensor:
        return self.net((xy - self.center) / self.half_extent)


def fit_wall_distance_2d(case: Case2D, clip: float = 0.5, steps: int = 4000, seed: int = 0) -> WallDistanceNet2D:
    """Fit a smooth signed distance; magnitude from boundary KD-tree, sign from Polygon.sdf."""
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    poly = case.poly
    edge = np.linspace(0.0, 1.0, 64, endpoint=False)[:, None, None]  # (E, 1, 1)
    p0, p1 = poly, np.roll(poly, -1, axis=0)
    surface = ((1.0 - edge) * p0[None, :, :] + edge * p1[None, :, :]).reshape(-1, 2)
    tree = cKDTree(surface)
    # dense samples: tunnel + near-body shell + surface jitter
    n_seg = len(poly)
    tang = p1 - p0
    tang /= np.linalg.norm(tang, axis=1, keepdims=True) + 1e-12
    normal = np.c_[tang[:, 1], -tang[:, 0]]  # outward for CCW
    sel = rng.integers(0, n_seg, 80_000)
    t = rng.random(80_000)
    base = (1 - t)[:, None] * p0[sel] + t[:, None] * p1[sel]
    jitter = rng.normal(0.0, 0.03, (80_000, 1)) * normal[sel]
    pts = np.vstack([
        np.c_[rng.uniform(case.x_min, case.x_max, 60_000), rng.uniform(case.y_min, case.y_max, 60_000)],
        base + jitter,
        surface[rng.choice(len(surface), 40_000)],
    ])
    magnitude = tree.query(pts)[0]
    sdf = case.airfoil.sdf({"x": pts[:, 0:1], "y": pts[:, 1:2]}, {})["sdf"].reshape(-1)
    # Polygon.sdf > 0 inside solid; we want d > 0 in fluid
    dist = np.clip(np.where(sdf > 0.0, -magnitude, magnitude), -clip, clip)

    model = WallDistanceNet2D(case.x_min, case.x_max, case.y_min, case.y_max, clip=clip)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    X = torch.tensor(pts, dtype=torch.float32, device=device)
    Y = torch.tensor(dist[:, None], dtype=torch.float32, device=device)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    near_w = 1.0 + 9.0 * (Y.abs() < 0.08).float()
    for _ in range(steps):
        idx = torch.randint(0, X.shape[0], (8192,), device=device)
        loss = (near_w[idx] * (model(X[idx]) - Y[idx]) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        on_surf = model(torch.tensor(surface[::2], dtype=torch.float32, device=device)).abs()
        pred = model(X).squeeze(1)
        err = (pred - Y.squeeze(1)).abs()
        near = Y.squeeze(1).abs() < 0.08
    logger.info(
        "2D wall-distance: mean |err|=%.2e (near %.2e), on surface mean=%.2e p99=%.2e",
        float(err.mean()), float(err[near].mean()), float(on_surf.mean()), float(on_surf.quantile(0.99)),
    )
    for p in model.parameters():
        p.requires_grad_(False)
    return model.cpu()


class HardFarFieldArch(FullyConnectedArch):
    """u = u_inf + phi(x, y) * N(x, y) for the velocities, phi = 0 on the inlet and the top/bottom walls.

    The far-field Dirichlet conditions hold exactly, so the network can no longer
    reach a low loss with a parallel shear flow u(y) that is an exact
    Navier-Stokes solution everywhere and only violates the inlet in a thin band.
    """

    def __init__(self, *args, inflow: Tuple[float, float], x_min: float, y_min: float, y_max: float,
                 width: float, **kwargs) -> None:  # noqa: ANN002, ANN003
        super().__init__(*args, **kwargs)
        self.register_buffer("inflow", torch.tensor(inflow, dtype=torch.float32))
        self.x_min, self.y_min, self.y_max, self.width = float(x_min), float(y_min), float(y_max), float(width)

    def _tensor_forward(self, x: torch.Tensor) -> torch.Tensor:
        raw = super()._tensor_forward(x)  # velocities without offset: deviation from free stream
        px, py = x[..., 0:1], x[..., 1:2]
        phi = (torch.tanh((px - self.x_min) / self.width)
               * torch.tanh((py - self.y_min) / self.width)
               * torch.tanh((self.y_max - py) / self.width))
        return torch.cat([self.inflow + phi * raw[..., 0:2], raw[..., 2:3]], dim=-1)


class HardNoSlip2DArch(FullyConnectedArch):
    """Velocities multiplied by tanh(d/δ); d = signed distance to the airfoil (fluid > 0).

    Combined with free-stream output shift this yields u = tanh(d/δ) * (u_inf + N),
    so the wall is exactly no-slip and a thick stagnant slab is no longer an
    exact, low-loss solution of the boundary condition.
    """

    def __init__(self, *args, distance_net: WallDistanceNet2D, delta: float,
                 hard_far_field: bool = False, inflow: Tuple[float, float] = (1.0, 0.0),
                 x_min: float = 0.0, y_min: float = 0.0, y_max: float = 0.0, width: float = 0.5,
                 **kwargs) -> None:  # noqa: ANN002, ANN003
        super().__init__(*args, **kwargs)
        self.distance_net = distance_net
        self.delta = float(delta)
        self.eps = 1e-3 * float(delta)
        self.hard_far_field = bool(hard_far_field)
        self.register_buffer("inflow", torch.tensor(inflow, dtype=torch.float32))
        self.x_min, self.y_min, self.y_max, self.width = float(x_min), float(y_min), float(y_max), float(width)

    def _no_slip_factor(self, x: torch.Tensor) -> torch.Tensor:
        d = self.distance_net(x[..., 0:2])
        return torch.tanh((torch.sqrt(d * d + self.eps**2) - self.eps) / self.delta)

    def _tensor_forward(self, x: torch.Tensor) -> torch.Tensor:
        raw = super()._tensor_forward(x)
        f = self._no_slip_factor(x)
        if self.hard_far_field:
            px, py = x[..., 0:1], x[..., 1:2]
            phi = (torch.tanh((px - self.x_min) / self.width)
                   * torch.tanh((py - self.y_min) / self.width)
                   * torch.tanh((self.y_max - py) / self.width))
            vel = f * (self.inflow + phi * raw[..., 0:2])
            return torch.cat([vel, raw[..., 2:3]], dim=-1)
        return torch.cat([raw[..., 0:2] * f, raw[..., 2:3]], dim=-1)


def make_network_2d(cfg: DictConfig, case: Case2D, distance_net: Optional[WallDistanceNet2D] = None) -> Arch:
    cx, hx = 0.5 * (case.x_min + case.x_max), 0.5 * (case.x_max - case.x_min)
    cy, hy = 0.5 * (case.y_min + case.y_max), 0.5 * (case.y_max - case.y_min)
    inputs = [Key("x", scale=(cx, hx)), Key("y", scale=(cy, hy))]
    net_cfg = cfg.custom.network
    hard_far_field = bool(net_cfg.get("hard_far_field", False))
    hard_no_slip = bool(net_cfg.get("hard_no_slip", False))
    use_offset = bool(net_cfg.freestream_offset) and not hard_far_field
    if use_offset:
        outputs = [Key("u", scale=(case.inflow[0], 1.0)), Key("v", scale=(case.inflow[1], 1.0)), Key("p")]
    else:
        outputs = [Key("u"), Key("v"), Key("p")]
    fc = cfg.arch.fully_connected
    common = dict(
        input_keys=inputs,
        output_keys=outputs,
        activation_fn=Activation[str(fc.activation_fn).upper()],
        layer_size=int(fc.layer_size),
        nr_layers=int(fc.nr_layers),
        skip_connections=bool(fc.skip_connections),
        weight_norm=bool(fc.weight_norm),
    )
    if hard_no_slip:
        if distance_net is None:
            raise ValueError("hard_no_slip requires a fitted WallDistanceNet2D")
        if str(net_cfg.arch) != "fully_connected":
            raise ValueError("custom.network.hard_no_slip needs arch=fully_connected")
        net = HardNoSlip2DArch(
            adaptive_activations=bool(fc.adaptive_activations),
            distance_net=distance_net,
            delta=float(net_cfg.get("hard_no_slip_delta", 0.04)),
            hard_far_field=hard_far_field,
            inflow=case.inflow,
            x_min=case.x_min, y_min=case.y_min, y_max=case.y_max,
            width=float(net_cfg.get("hard_far_field_width", 0.5)),
            **common,
        )
    elif hard_far_field:
        if str(net_cfg.arch) != "fully_connected":
            raise ValueError("custom.network.hard_far_field needs arch=fully_connected")
        net = HardFarFieldArch(adaptive_activations=bool(fc.adaptive_activations), inflow=case.inflow,
                               x_min=case.x_min, y_min=case.y_min, y_max=case.y_max,
                               width=float(net_cfg.get("hard_far_field_width", 0.5)), **common)
    elif str(net_cfg.arch) == "fourier":
        freqs = [float(f) for f in net_cfg.fourier_frequencies]
        net = FourierNetArch(frequencies=("axis", freqs), frequencies_params=("axis", freqs), **common)
    else:
        net = FullyConnectedArch(adaptive_activations=bool(fc.adaptive_activations), **common)
    logger.info(
        "2D network: %s, free-stream offset=%s, hard far field=%s, hard no-slip=%s",
        type(net).__name__, use_offset, hard_far_field, hard_no_slip,
    )
    return net


def make_nodes_2d(net: Arch, case: Case2D, nu_multiplier: float = 1.0) -> List[Node]:
    nu = case.scales.nu_star * float(nu_multiplier)
    ns = NavierStokes(nu=nu, rho=case.scales.rho_star, dim=2, time=False)
    logger.info("2D NS nodes: nu*=%.4e (x%g), Re_eff=%.4g", nu, nu_multiplier, 1.0 / nu)
    return ns.make_nodes() + NormalDotVec(["u", "v"]).make_nodes() + [net.make_node(name="flow_network")]


def add_constraints_2d(domain: Domain, nodes: List[Node], case: Case2D, cfg: DictConfig) -> None:
    lw = cfg.custom.loss_weights
    x, y = sp.Symbol("x"), sp.Symbol("y")
    nx, ny = sp.Symbol("normal_x"), sp.Symbol("normal_y")
    tol = 1e-5 * (case.x_max - case.x_min)
    common = dict(batch_per_epoch=int(cfg.custom.sampling.batch_per_epoch))
    normalize = bool(cfg.custom.sampling.normalize_by_area)
    u_in, v_in = case.inflow

    def register(constraint, name: str, targets: Dict[str, float], batch: int) -> None:
        if normalize:
            T.normalize_constraint_by_area(constraint, targets, name, batch)
        domain.add_constraint(constraint, name)

    def boundary(name: str, geometry: Geometry, outvar: Dict[str, float], weight: float, criteria=None) -> None:
        batch = T._batch_size(cfg, name)
        w = {k: float(weight) for k in outvar}
        register(PointwiseBoundaryConstraint(nodes=nodes, geometry=geometry, outvar=outvar, batch_size=batch,
                                             criteria=criteria, lambda_weighting=dict(w), **common), name, w, batch)

    boundary("inlet", case.fluid, {"u": u_in, "v": v_in}, lw.inlet,
             sp.And(sp.Abs(x - case.x_min) < tol, nx < -0.5))
    boundary("outlet", case.fluid, {"p": 0.0}, lw.outlet, sp.And(sp.Abs(x - case.x_max) < tol, nx > 0.5))
    walls = sp.Or(sp.And(sp.Abs(y - case.y_min) < tol, ny < -0.5), sp.And(sp.Abs(y - case.y_max) < tol, ny > 0.5))
    wall_outvar = {"u": u_in, "v": v_in} if str(cfg.custom.tunnel.wall_bc) == "freestream" else {"normal_dot_vel": 0.0}
    boundary("walls", case.fluid, wall_outvar, lw.walls, walls)
    # Soft no-slip is redundant when hard_no_slip is on, but a light residual
    # still helps if the distance net is slightly off the surface.
    airfoil_w = float(lw.airfoil) * (0.1 if bool(cfg.custom.network.get("hard_no_slip", False)) else 1.0)
    if airfoil_w > 0.0:
        boundary("airfoil", case.airfoil, {"u": 0.0, "v": 0.0}, airfoil_w)

    warm = cfg.custom.get("warm_start", {}) or {}
    if bool(warm.get("panel_pressure", False)) and float(warm.get("panel_pressure_weight", 0.0)) > 0.0:
        panel = solve_panels(*clockwise_from_te(case.poly).T, case.conditions.alpha)
        invar = {"x": panel.x_mid.astype(np.float32).reshape(-1, 1),
                 "y": panel.y_mid.astype(np.float32).reshape(-1, 1)}
        outvar = {"p": (0.5 * panel.cp).astype(np.float32).reshape(-1, 1)}
        w = float(warm.panel_pressure_weight)
        domain.add_constraint(
            PointwiseConstraint.from_numpy(
                nodes=nodes, invar=invar, outvar=outvar, batch_size=min(256, len(panel.x_mid)),
                lambda_weighting={"p": np.full((len(panel.x_mid), 1), w, dtype=np.float32)},
            ),
            "panel_pressure",
        )
        logger.info("Panel-pressure warm-start: %d points, weight=%.3g, panel CL=%.3f",
                    len(panel.x_mid), w, panel.cl)

    pde = {"continuity": 0.0, "momentum_x": 0.0, "momentum_y": 0.0}
    for name, batch_key, weight, bounds in (
        ("interior", "interior", lw.pde, None),
        ("interior_near_field", "interior_near", lw.pde_near, case.near_bounds),
    ):
        batch = T._batch_size(cfg, batch_key)
        w = {k: float(weight) for k in pde}
        register(PointwiseInteriorConstraint(nodes=nodes, geometry=case.fluid, outvar=pde, batch_size=batch,
                                             bounds=bounds, lambda_weighting=dict(w), **common), name, w, batch)

    n_lines, n_pts = T._batch_size(cfg, "integral_lines"), T._batch_size(cfg, "integral_points")
    if float(lw.integral_continuity) > 0 and n_lines > 0:
        x_pos = sp.Symbol("x_pos")
        flux = u_in * (case.y_max - case.y_min)
        margin = 0.02 * (case.x_max - case.x_min)
        domain.add_constraint(
            IntegralBoundaryConstraint(
                nodes=nodes,
                geometry=Line((x_pos, case.y_min), (x_pos, case.y_max), 1),
                outvar={"normal_dot_vel": flux},
                batch_size=n_lines,
                integral_batch_size=n_pts,
                criteria=lambda invar, params: np.greater(case.fluid.sdf(invar, params)["sdf"], 0.0),
                lambda_weighting={"normal_dot_vel": float(lw.integral_continuity) / flux**2},
                parameterization={x_pos: (case.x_min + margin, case.x_max - margin)},
                **common,
            ),
            "integral_continuity",
        )


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def evaluate_2d(net: Arch, case: Case2D, cfg: DictConfig, eval_dir: Path, ckpt_meta: Dict) -> Dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.path import Path as MplPath

    data_dir, plots_dir = eval_dir / "data", eval_dir / "plots"
    data_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = net.to(device).eval()
    nodes = make_nodes_2d(net, case)
    keys = ["u", "v", "p", "u__x", "u__y", "v__x", "v__y", "continuity", "momentum_x", "momentum_y"]
    graph = Graph(nodes, [Key("x"), Key("y")], [Key.from_str(k) for k in keys]).to(device)

    def predict(pts: np.ndarray) -> Dict[str, np.ndarray]:
        out: Dict[str, List[np.ndarray]] = {}
        for s in range(0, len(pts), 16384):
            inv = {n: torch.tensor(pts[s:s + 16384, i:i + 1], dtype=torch.float32, device=device, requires_grad=True)
                   for i, n in enumerate("xy")}
            o = graph(inv)
            for k in keys:
                out.setdefault(k, []).append(o[k].detach().cpu().numpy().reshape(-1))
        return {k: np.concatenate(v) for k, v in out.items()}

    # ---- surface: Cp, forces (panel midpoints of the CCW polygon) ---------
    poly = case.poly
    p0, p1 = poly, np.roll(poly, -1, axis=0)
    mid = 0.5 * (p0 + p1)
    seg = p1 - p0
    ds = np.linalg.norm(seg, axis=1)
    normal = np.c_[seg[:, 1], -seg[:, 0]] / ds[:, None]  # outward for CCW
    f = predict(mid)
    nu, alpha = case.scales.nu_star, case.conditions.alpha
    cp = 2.0 * f["p"]  # p* = p / (rho V^2), p_inf = 0 (outlet)
    gx = np.stack([np.c_[f["u__x"], f["u__y"]], np.c_[f["v__x"], f["v__y"]]], axis=1)  # grad[i, comp, dir]
    strain = gx + np.transpose(gx, (0, 2, 1))
    tau = nu * np.einsum("ncd,nd->nc", strain, normal)
    f_p = (-f["p"][:, None] * normal * ds[:, None]).sum(axis=0)
    f_v = (tau * ds[:, None]).sum(axis=0)

    def lift_drag(force: np.ndarray) -> Tuple[float, float]:
        q_c = 0.5  # 0.5 rho* U*^2 * c*
        return float((-force[0] * math.sin(alpha) + force[1] * math.cos(alpha)) / q_c), \
            float((force[0] * math.cos(alpha) + force[1] * math.sin(alpha)) / q_c)

    cl_p, cd_p = lift_drag(f_p)
    cl_v, cd_v = lift_drag(f_v)
    upper_mask = normal[:, 1] >= 0.0
    i_stag = int(np.argmax(cp))

    panel = solve_panels(*clockwise_from_te(poly).T, alpha)

    # flux conservation and residuals
    ys = np.linspace(case.y_min, case.y_max, 801)
    flux = {}
    for x0 in (-2.5, -1.0, -0.25, 0.5, 1.5, 3.0, 6.5):
        pts = np.c_[np.full_like(ys, x0), ys]
        inside = MplPath(poly).contains_points(pts)
        u = predict(pts)["u"]
        u[inside] = 0.0
        flux[f"{x0:+.2f}"] = float(np.trapz(u, ys) / (case.inflow[0] * (case.y_max - case.y_min)))
    wall_speed = float(np.hypot(f["u"], f["v"]).max())

    summary = {
        "evaluated_at": _dt.datetime.now().isoformat(timespec="seconds"),
        "checkpoint": ckpt_meta,
        "Re_chord": case.reynolds,
        "alpha_deg": case.conditions.alpha_deg,
        "nu_star": nu,
        "network": OmegaConf.to_container(cfg.custom.network, resolve=True),
        "pinn": {
            "CL": cl_p + cl_v, "CD": cd_p + cd_v, "CL_pressure": cl_p, "CD_pressure": cd_p,
            "CL_viscous": cl_v, "CD_viscous": cd_v,
            "Cp_max": float(cp.max()), "x_c_at_Cp_max": float(mid[i_stag, 0]), "Cp_min": float(cp.min()),
            "max_wall_speed_star": wall_speed,
        },
        "panel_inviscid": {"CL": panel.cl, "Cp_max": float(panel.cp.max()), "Cp_min": float(panel.cp.min())},
        "flux_ratio_Q_over_Qinf": flux,
    }
    (data_dir / "metadata.json").write_text(json.dumps(summary, indent=2, default=str))
    np.savetxt(data_dir / "surface_cp.csv", np.c_[mid, upper_mask, cp, f["u"], f["v"], tau],
               delimiter=",", header="x_c,y_c,upper,Cp,u,v,tau_x,tau_y", comments="")
    np.savetxt(data_dir / "panel_cp.csv", np.c_[panel.x_mid, panel.y_mid, panel.upper, panel.cp],
               delimiter=",", header="x_c,y_c,upper,Cp", comments="")

    # ---- Cp(x/c) plot ------------------------------------------------------
    title = (f"AG25 2D, Re = {case.reynolds:.3g}, α = {case.conditions.alpha_deg:g}°, "
             f"step {ckpt_meta.get('step')} | PINN C_L = {cl_p + cl_v:.3f}, panel C_L = {panel.cl:.3f}")
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for mask, style, lab in ((upper_mask, "-", "PINN górna"), (~upper_mask, "--", "PINN dolna")):
        o = np.argsort(mid[mask, 0])
        ax.plot(mid[mask, 0][o], cp[mask][o], style, color="C0", lw=1.5, label=lab)
    for mask, style, lab in ((panel.upper, "-", "panel (nielepki) górna"), (~panel.upper, "--", "panel dolna")):
        o = np.argsort(panel.x_mid[mask])
        ax.plot(panel.x_mid[mask][o], panel.cp[mask][o], style, color="0.45", lw=1.0, label=lab)
    ax.invert_yaxis()
    ax.axhline(0, color="0.7", lw=0.6)
    ax.set_xlabel("x / c")
    ax.set_ylabel("$C_p$")
    ax.set_title(title, fontsize=8)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    fig.savefig(plots_dir / "cp_2d.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ---- field maps --------------------------------------------------------
    up, down, vert = (float(v) for v in cfg.custom.evaluate.field_margin)
    nxg, nyg = (int(v) for v in cfg.custom.evaluate.field_resolution)
    X, Y = np.meshgrid(np.linspace(-up, 1 + down, nxg), np.linspace(-vert, vert, nyg), indexing="xy")
    pts = np.c_[X.ravel(), Y.ravel()]
    inside = MplPath(poly).contains_points(pts)
    g = predict(pts)
    fields = {k: np.where(inside, np.nan, g[k]).reshape(X.shape) for k in ("u", "v", "p")}
    speed = np.hypot(fields["u"], fields["v"])
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.4), constrained_layout=True)
    panels = [(axes[0, 0], 2 * fields["p"], "$C_p$", "RdBu_r"), (axes[0, 1], speed, "|u| / V∞ + linie prądu", "viridis"),
              (axes[1, 0], fields["u"], "u / V∞", "viridis"), (axes[1, 1], fields["v"], "v / V∞ (pionowa)", "RdBu_r")]
    for ax, field, ttl, cmap in panels:
        lim = np.nanpercentile(np.abs(field), 99.5) if cmap == "RdBu_r" else None
        kw = dict(vmin=-lim, vmax=lim) if lim else {}
        cs = ax.contourf(X, Y, field, levels=60, cmap=cmap, **kw)
        fig.colorbar(cs, ax=ax, shrink=0.85)
        ax.fill(poly[:, 0], poly[:, 1], color="0.2", zorder=5)
        ax.set_aspect("equal")
        ax.set_title(ttl, fontsize=9)
        ax.set_xlabel("x / c")
        ax.set_ylabel("y / c")
    axes[0, 1].streamplot(X[0], Y[:, 0], np.ma.masked_invalid(fields["u"]), np.ma.masked_invalid(fields["v"]),
                          density=1.1, color="k", linewidth=0.45, arrowsize=0.6, zorder=4)
    fig.suptitle(title, fontsize=9)
    fig.savefig(plots_dir / "fields_2d.png", dpi=300)
    plt.close(fig)

    logger.info(
        "2D result: Cp_max=%.3f at x/c=%.3f, Cp_min=%.3f | PINN CL=%.4f (p %.4f, visc %.4f), CD=%.4f | "
        "panel CL=%.4f | flux %s | max wall speed %.3f",
        cp.max(), mid[i_stag, 0], cp.min(), cl_p + cl_v, cl_p, cl_v, cd_p + cd_v, panel.cl,
        {k: round(v, 3) for k, v in flux.items()}, wall_speed,
    )
    return summary


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
@modulus.sym.main(config_path="conf", config_name="config_2d")
def run(cfg: ModulusConfig) -> None:
    stop = T.GracefulStop()
    paths = ExperimentPaths.from_run_dir(os.getcwd())
    paths.make_train_dirs()
    case = Case2D(cfg)
    distance_net = None
    if bool(cfg.custom.network.get("hard_no_slip", False)):
        dist_path = paths.root / "wall_distance_2d.pt"
        if bool(cfg.custom.experiment.resume) and dist_path.is_file():
            distance_net = WallDistanceNet2D(case.x_min, case.x_max, case.y_min, case.y_max)
            distance_net.load_state_dict(torch.load(dist_path, map_location="cpu", weights_only=True))
            for p in distance_net.parameters():
                p.requires_grad_(False)
            logger.info("Loaded wall-distance net from %s", dist_path)
        else:
            distance_net = fit_wall_distance_2d(case)
            if not bool(cfg.custom.evaluate.only):
                torch.save(distance_net.state_dict(), dist_path)
    net = make_network_2d(cfg, case, distance_net=distance_net)

    if not bool(cfg.custom.evaluate.only):
        write_config_snapshot(cfg, paths, resume=bool(cfg.custom.experiment.resume))
        saver = T.MilestoneSaver(net, paths, int(cfg.custom.experiment.save_milestone_freq),
                                 extra={"experiment": paths.root.name, "dims": 2})
        curriculum = cfg.custom.curriculum
        if bool(curriculum.enabled):
            domains = []
            for i, m in enumerate(float(v) for v in curriculum.nu_multipliers):
                d = Domain(name=f"stage_{i:02d}_nu_x{m:g}")
                add_constraints_2d(d, make_nodes_2d(net, case, m), case, cfg)
                domains.append((1, d))
            solver: Solver = T.ExperimentSequentialSolver(cfg, domains)
        else:
            domain = Domain(name="ag25_2d")
            add_constraints_2d(domain, make_nodes_2d(net, case), case, cfg)
            solver = T.ExperimentSolver(cfg, domain)
        solver.milestone_saver = saver  # type: ignore[attr-defined]
        try:
            solver.solve(sigterm_handler=stop)
            T._save_on_stop(solver, stop, paths)
        finally:
            stage = solver._stage_name() if isinstance(solver, T._MilestoneMixin) else None  # type: ignore[attr-defined]
            saver.save_final(T._current_step(solver, paths), stage)
            T._tidy_tensorboard(paths)

    requested = cfg.custom.evaluate.get("checkpoint", None)
    ckpt = paths.root / requested if requested else paths.checkpoints / "final_model.pt"
    meta = load_checkpoint(net, ckpt, map_location="cpu")
    evaluate_2d(net, case, cfg, paths.eval_dir("eval_final" if not requested else f"eval_{Path(str(requested)).stem}"), meta)


if __name__ == "__main__":
    run()
