"""Train the wing PINN with NVIDIA Modulus-Sym 1.8.

Usage
-----
    python train.py                               # new experiment outputs/<stl>_run_<nr>/
    python train.py training.max_steps=20000      # Hydra overrides
    python train.py custom.curriculum.enabled=true
    python train.py custom.experiment.resume=true custom.experiment.resume_dir=outputs/ag25_120cm_run_001

Experiment folder (see src/experiment.py):
    config_snapshot.yaml                      resolved config of this run
    train/flow_network.0.pth, optim_*.pth     rolling Modulus checkpoint (resume)
    train/checkpoints/step_XXXXXX.pt          milestones (never overwritten)
    train/checkpoints/final_model.pt          written on completion and on Ctrl+C
    train/monitors/*.csv                      force coefficients / residual history
    train/tensorboard/                        loss history
    train/inferencers, train/constraints      .vtp dumps for ParaView
"""

from __future__ import annotations

import logging
import math
import os
import re
import shutil
import signal
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Tuple

import numpy as np
import sympy
import torch
from omegaconf import DictConfig, OmegaConf
from sympy import Symbol
from torch.utils.tensorboard import SummaryWriter

import src.experiment  # noqa: F401  (registers the `experiment_dir` resolver before Hydra runs)
import modulus.sym
import modulus.sym.trainer as modulus_trainer
from modulus.sym.domain import Domain
from modulus.sym.domain.constraint import (
    Constraint,
    IntegralBoundaryConstraint,
    PointwiseBoundaryConstraint,
    PointwiseConstraint,
    PointwiseInteriorConstraint,
)
from modulus.sym.geometry.primitives_3d import Plane
from modulus.sym.domain.inferencer import PointwiseInferencer
from modulus.sym.domain.monitor import PointwiseMonitor
from modulus.sym.hydra import ModulusConfig, to_absolute_path
from modulus.sym.models.arch import Arch
from modulus.sym.node import Node
from modulus.sym.solver import SequentialSolver, Solver

from src.case import WingCase, build_case
from src.experiment import (
    FINAL_CHECKPOINT,
    ExperimentPaths,
    milestone_name,
    save_milestone,
    step_from_modulus_dir,
    write_config_snapshot,
)
from src.logging_utils import log_field_diagnostics, log_optimizer_lr, setup_run_logging
from src.model import (
    FLOW_NETWORK_NAME,
    apply_freestream_init_bias,
    fit_wall_distance,
    fold_output_shift_into_bias,
    hard_no_slip_enabled,
    make_flow_network,
    make_nodes,
    network_output_shift,
    set_hard_no_slip_enforced,
)
from src.sampling import near_field_mode, sample_near_field_sdf

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Constraints
# --------------------------------------------------------------------------- #
def _const_weights(keys: List[str], weight: float) -> Dict[str, float]:
    return {k: float(weight) for k in keys}


def _batch_size(cfg: DictConfig, name: str, default: int = 0) -> int:
    """Effective collocation batch: `batch_size.<name> * batch_size.multiplier`."""
    raw = cfg.batch_size.get(name, default)
    if raw is None:
        return 0
    base = float(raw)
    if base <= 0:
        return 0
    multiplier = float(cfg.batch_size.get("multiplier", 1.0))
    return max(int(round(base * multiplier)), 1)


# Clamp for the wall-distance weight of the PDE residuals (solver length units).
SDF_WEIGHT_MIN = 0.1
SDF_WEIGHT_MAX = 1.0


def _sdf_weight() -> sympy.Basic:
    """Wall-distance weight clamped to [SDF_WEIGHT_MIN, SDF_WEIGHT_MAX].

    The raw `sdf` goes to zero at the wall (residuals in the boundary layer are
    switched off) and grows to several chords in the far field (it dominates
    the loss); the clamp removes both extremes.
    """
    return sympy.Min(sympy.Max(Symbol("sdf"), SDF_WEIGHT_MIN), SDF_WEIGHT_MAX)


def normalize_constraint_by_area(
    constraint: Constraint,
    target_weights: Mapping[str, float],
    name: str,
    batch_size: int,
) -> Dict[str, Tuple[float, float]]:
    """Rescale `lambda_weighting` so that one batch carries exactly `target_weights`.

    Modulus-Sym 1.8 keeps the two factors of the pointwise loss separately in
    the (fixed) constraint dataset:

        dataset.lambda_weighting[key]   (N, 1) tensor, user weight only
        dataset.invar["area"]           (N, 1) tensor, |D_k| / batch_size

    and `PointwiseLossNorm` evaluates  sum_batch(lambda * |r|^2 * area),  a Monte
    Carlo integral over the domain. The weight a batch really carries is
    therefore  mean(lambda * area) * batch_size = lambda_mean * |D_k|,  which
    ties the importance of a constraint to the size of its domain.

    Here every `lambda_weighting[key]` is multiplied (in place) by
    `target / raw_batch_w`, so that  mean(lambda * area) * batch_size == target
    and the loss becomes the weighted MSE  target * mean(|r|^2).  A spatially
    varying lambda (e.g. the SDF weight) keeps its shape; only its level changes.

    Returns {key: (raw_batch_w, norm_batch_w)}.
    """
    dataset = constraint.dataset
    lambdas = getattr(dataset, "lambda_weighting", None)
    invar = getattr(dataset, "invar", None)
    if not isinstance(lambdas, dict) or not isinstance(invar, dict) or "area" not in invar:
        raise TypeError(
            f"Constraint '{name}': normalize_by_area needs a fixed pointwise dataset with "
            f"`lambda_weighting` and `invar['area']` (got {type(dataset).__name__})"
        )
    missing = sorted(set(target_weights) - set(lambdas))
    if missing:
        raise KeyError(f"Constraint '{name}': no lambda_weighting for {missing} (has {sorted(lambdas)})")

    area = invar["area"].double()
    result: Dict[str, Tuple[float, float]] = {}
    for key, target in target_weights.items():
        weights = lambdas[key]
        raw = float((weights.double() * area).mean()) * batch_size
        if not math.isfinite(raw) or raw <= 0.0:
            raise ValueError(f"Constraint '{name}' [{key}]: raw batch weight is {raw!r}, cannot normalise")
        weights.mul_(float(target) / raw)
        norm = float((weights.double() * area).mean()) * batch_size
        result[key] = (raw, norm)

    logger.info(
        "normalize_by_area %-20s (batch %5d, |D|=%9.4f) raw_batch_w -> norm_batch_w: %s",
        name,
        batch_size,
        float(area.mean()) * batch_size,
        " | ".join(f"{k} {raw:.4g} -> {norm:.4g}" for k, (raw, norm) in result.items()),
    )
    return result


def add_constraints(
    domain: Domain,
    nodes: List[Node],
    case: WingCase,
    cfg: DictConfig,
    *,
    wing_mode: str = "no_slip",
    wing_weight: Optional[float] = None,
    freestream_volume: bool = False,
    freestream_volume_weight: float = 2.0,
) -> None:
    """Assemble BC + PDE constraints.

    `wing_mode`: "no_slip" | "slip" | "none"
    `freestream_volume`: auxiliary volume Dirichlet u*=u*_inf (warmup escape).
    """
    geo = case.geometry
    crit = geo.criteria
    sampling = cfg.custom.sampling
    lw = cfg.custom.loss_weights
    common = dict(
        batch_per_epoch=int(sampling.batch_per_epoch),
        quasirandom=bool(sampling.quasirandom),
    )
    normalize = bool(sampling.get("normalize_by_area", False))
    u_in, v_in, w_in = case.scales.inflow_star
    w_wing = float(lw.wing if wing_weight is None else wing_weight)

    def register(constraint: Constraint, name: str, targets: Mapping[str, float], batch_size: int) -> None:
        """Add the constraint; `targets` are the per-batch weights from `custom.loss_weights`."""
        if normalize:
            normalize_constraint_by_area(constraint, targets, name, batch_size)
        domain.add_constraint(constraint, name)

    # ---- inlet: prescribed free-stream velocity --------------------------- #
    inlet_w = _const_weights(["u", "v", "w"], lw.inlet)
    register(
        PointwiseBoundaryConstraint(
            nodes=nodes,
            geometry=geo.fluid,
            outvar={"u": u_in, "v": v_in, "w": w_in},
            batch_size=_batch_size(cfg, "inlet"),
            criteria=crit.inlet,
            lambda_weighting=inlet_w,
            **common,
        ),
        "inlet",
        inlet_w,
        _batch_size(cfg, "inlet"),
    )

    # ---- outlet: reference pressure --------------------------------------- #
    outlet_w = _const_weights(["p"], lw.outlet)
    register(
        PointwiseBoundaryConstraint(
            nodes=nodes,
            geometry=geo.fluid,
            outvar={"p": 0.0},
            batch_size=_batch_size(cfg, "outlet"),
            criteria=crit.outlet,
            lambda_weighting=outlet_w,
            **common,
        ),
        "outlet",
        outlet_w,
        _batch_size(cfg, "outlet"),
    )

    # ---- wing surface: slip / no-slip / omitted --------------------------- #
    if wing_mode == "no_slip":
        wing_w = _const_weights(["u", "v", "w"], w_wing)
        register(
            PointwiseBoundaryConstraint(
                nodes=nodes,
                geometry=geo.wing,
                outvar={"u": 0.0, "v": 0.0, "w": 0.0},
                batch_size=_batch_size(cfg, "wing"),
                criteria=crit.wing,
                lambda_weighting=wing_w,
                **common,
            ),
            "wing_no_slip",
            wing_w,
            _batch_size(cfg, "wing"),
        )
    elif wing_mode == "slip":
        slip_w = _const_weights(["normal_dot_vel"], w_wing)
        register(
            PointwiseBoundaryConstraint(
                nodes=nodes,
                geometry=geo.wing,
                outvar={"normal_dot_vel": 0.0},
                batch_size=_batch_size(cfg, "wing"),
                criteria=crit.wing,
                lambda_weighting=slip_w,
                **common,
            ),
            "wing_slip",
            slip_w,
            _batch_size(cfg, "wing"),
        )
    elif wing_mode == "none":
        pass
    else:
        raise ValueError(f"Unknown wing_mode '{wing_mode}'")

    # ---- tunnel walls: slip (n.u = 0) or free-stream Dirichlet ------------ #
    wall_bc = str(cfg.custom.tunnel.wall_bc).lower()
    if wall_bc == "slip":
        wall_outvar: Dict[str, float] = {"normal_dot_vel": 0.0}
    elif wall_bc == "freestream":
        wall_outvar = {"u": u_in, "v": v_in, "w": w_in}
    else:
        raise ValueError(f"Unknown tunnel.wall_bc '{wall_bc}' (use 'slip' or 'freestream')")
    walls_w = _const_weights(list(wall_outvar.keys()), lw.walls)
    register(
        PointwiseBoundaryConstraint(
            nodes=nodes,
            geometry=geo.fluid,
            outvar=wall_outvar,
            batch_size=_batch_size(cfg, "walls"),
            criteria=crit.walls,
            lambda_weighting=walls_w,
            **common,
        ),
        f"walls_{wall_bc}",
        walls_w,
        _batch_size(cfg, "walls"),
    )

    # ---- symmetry plane y = 0 (half model) ------------------------------- #
    if geo.half_model and crit.symmetry is not None:
        sym_outvar = {"v": 0.0, "u__y": 0.0, "w__y": 0.0}
        sym_w = _const_weights(list(sym_outvar.keys()), lw.symmetry)
        register(
            PointwiseBoundaryConstraint(
                nodes=nodes,
                geometry=geo.fluid,
                outvar=sym_outvar,
                batch_size=_batch_size(cfg, "symmetry"),
                criteria=crit.symmetry,
                lambda_weighting=sym_w,
                **common,
            ),
            "symmetry",
            sym_w,
            _batch_size(cfg, "symmetry"),
        )

    # ---- interior: Navier-Stokes residuals -------------------------------- #
    pde_keys = ["continuity", "momentum_x", "momentum_y", "momentum_z"]
    pde_outvar = {k: 0.0 for k in pde_keys}
    use_sdf = bool(sampling.sdf_weighting)

    def pde_targets(multiplier: float = 1.0) -> Dict[str, float]:
        return {k: float(lw.interior[k]) * float(multiplier) for k in pde_keys}

    def pde_lambdas(targets: Mapping[str, float]) -> Dict[str, object]:
        if use_sdf:
            return {k: w * _sdf_weight() for k, w in targets.items()}
        return dict(targets)

    interior_w = pde_targets()
    register(
        PointwiseInteriorConstraint(
            nodes=nodes,
            geometry=geo.fluid,
            outvar=pde_outvar,
            batch_size=_batch_size(cfg, "interior"),
            lambda_weighting=pde_lambdas(interior_w),
            **common,
        ),
        "interior",
        interior_w,
        _batch_size(cfg, "interior"),
    )

    nf_cfg = sampling.get("near_field", {}) or {}
    near_bs = _batch_size(cfg, "interior_near")
    if bool(nf_cfg.get("enabled", False)) and near_bs > 0:
        near_w = pde_targets(float(lw.get("interior_near_multiplier", 1.0)))
        mode = near_field_mode(nf_cfg)
        if mode == "sdf":
            n_total = near_bs * int(sampling.batch_per_epoch)
            invar_nf, _stats = sample_near_field_sdf(case, nf_cfg, n_total)
            outvar_nf = {k: np.zeros((n_total, 1), dtype=np.float32) for k in pde_keys}
            # equal pointwise lambdas; normalize_by_area sets the batch total
            lambda_nf = {k: np.full((n_total, 1), float(near_w[k]), dtype=np.float32) for k in pde_keys}
            register(
                PointwiseConstraint.from_numpy(
                    nodes=nodes,
                    invar=invar_nf,
                    outvar=outvar_nf,
                    batch_size=near_bs,
                    lambda_weighting=lambda_nf,
                ),
                "interior_near_field",
                near_w,
                near_bs,
            )
        elif mode == "box":
            if geo.near_field_bounds is None:
                logger.warning("near_field.mode=box but near_field_bounds is None - skipping interior_near")
            else:
                register(
                    PointwiseInteriorConstraint(
                        nodes=nodes,
                        geometry=geo.fluid,
                        outvar=pde_outvar,
                        batch_size=near_bs,
                        bounds=geo.near_field_bounds.as_sympy_bounds(),
                        lambda_weighting=pde_lambdas(near_w),
                        **common,
                    ),
                    "interior_near_field",
                    near_w,
                    near_bs,
                )
        else:
            raise ValueError(f"Unknown near_field.mode '{mode}' (use 'box' or 'sdf')")

    # Legacy auxiliary volume Dirichlet (prefer build_freestream_warmup_domain).
    if freestream_volume:
        fs_bs = max(_batch_size(cfg, "interior"), 256)
        fs_w = _const_weights(["u", "v", "w"], float(freestream_volume_weight))
        register(
            PointwiseInteriorConstraint(
                nodes=nodes,
                geometry=geo.fluid,
                outvar={"u": u_in, "v": v_in, "w": w_in},
                batch_size=fs_bs,
                lambda_weighting=fs_w,
                **common,
            ),
            "freestream_volume",
            fs_w,
            fs_bs,
        )

    add_integral_continuity(domain, nodes, case, cfg)


def build_freestream_warmup_domain(
    case: WingCase,
    cfg: DictConfig,
    flow_net: Arch,
    *,
    name: str = "escape_freestream_warmup",
    weight: float = 2.0,
    include_wing_slip: bool = False,
) -> Domain:
    """Supervised freestream fit only — no wing_no_slip and no Navier–Stokes residuals.

    Targets u*=u*_inf, p*=0 in the fluid volume and on the outer tunnel faces so
    the network leaves the stage near uniform freestream instead of being pulled
    toward a stagnant wing BC / PDE trap.
    """
    geo = case.geometry
    crit = geo.criteria
    sampling = cfg.custom.sampling
    common = dict(
        batch_per_epoch=int(sampling.batch_per_epoch),
        quasirandom=bool(sampling.quasirandom),
    )
    normalize = bool(sampling.get("normalize_by_area", False))
    u_in, v_in, w_in = case.scales.inflow_star
    # Flow network only — no PDE / NormalDotVec unless wing slip is requested.
    if include_wing_slip:
        nodes = make_nodes(flow_net, case.scales)
    else:
        nodes = [flow_net.make_node(name=FLOW_NETWORK_NAME)]
    domain = Domain(name=name)

    def register(constraint: Constraint, cname: str, targets: Mapping[str, float], batch_size: int) -> None:
        if normalize:
            normalize_constraint_by_area(constraint, targets, cname, batch_size)
        domain.add_constraint(constraint, cname)

    vel_p = {"u": u_in, "v": v_in, "w": w_in, "p": 0.0}
    vel = {"u": u_in, "v": v_in, "w": w_in}
    w = float(weight)

    vol_bs = max(_batch_size(cfg, "interior"), 256)
    vol_w = _const_weights(list(vel_p.keys()), w)
    register(
        PointwiseInteriorConstraint(
            nodes=nodes,
            geometry=geo.fluid,
            outvar=dict(vel_p),
            batch_size=vol_bs,
            lambda_weighting=vol_w,
            **common,
        ),
        "freestream_volume",
        vol_w,
        vol_bs,
    )

    for face_name, criteria, outvar, bs_name in (
        ("freestream_inlet", crit.inlet, vel, "inlet"),
        ("freestream_walls", crit.walls, vel, "walls"),
    ):
        bs = max(_batch_size(cfg, bs_name), 64)
        tw = _const_weights(list(outvar.keys()), w)
        register(
            PointwiseBoundaryConstraint(
                nodes=nodes,
                geometry=geo.fluid,
                outvar=dict(outvar),
                batch_size=bs,
                criteria=criteria,
                lambda_weighting=tw,
                **common,
            ),
            face_name,
            tw,
            bs,
        )

    out_bs = max(_batch_size(cfg, "outlet"), 64)
    out_w = _const_weights(["p", "u", "v", "w"], w)
    register(
        PointwiseBoundaryConstraint(
            nodes=nodes,
            geometry=geo.fluid,
            outvar=dict(vel_p),
            batch_size=out_bs,
            criteria=crit.outlet,
            lambda_weighting=out_w,
            **common,
        ),
        "freestream_outlet",
        out_w,
        out_bs,
    )

    if geo.half_model and crit.symmetry is not None:
        # Keep mirror plane consistent with freestream (v*=0).
        sym_out = {"v": 0.0}
        sym_bs = max(_batch_size(cfg, "symmetry"), 64)
        sym_w = _const_weights(["v"], w)
        register(
            PointwiseBoundaryConstraint(
                nodes=nodes,
                geometry=geo.fluid,
                outvar=sym_out,
                batch_size=sym_bs,
                criteria=crit.symmetry,
                lambda_weighting=sym_w,
                **common,
            ),
            "freestream_symmetry",
            sym_w,
            sym_bs,
        )

    if include_wing_slip:
        slip_bs = max(_batch_size(cfg, "wing"), 64)
        slip_w = _const_weights(["normal_dot_vel"], w)
        register(
            PointwiseBoundaryConstraint(
                nodes=nodes,
                geometry=geo.wing,
                outvar={"normal_dot_vel": 0.0},
                batch_size=slip_bs,
                criteria=crit.wing,
                lambda_weighting=slip_w,
                **common,
            ),
            "wing_slip",
            slip_w,
            slip_bs,
        )

    logger.info(
        "Freestream warmup domain '%s': constraints=%s (no wing_no_slip, no PDE residuals)%s",
        name,
        sorted(domain.constraints.keys()),
        " + wing_slip" if include_wing_slip else "",
    )
    return domain


def add_integral_continuity(domain: Domain, nodes: List[Node], case: WingCase, cfg: DictConfig) -> None:
    """Volume flux through cross-sections x = const must equal the inlet flux.

    The pointwise continuity residual alone lets the network drain fluid through
    a small, systematic negative divergence (run_009 lost 11 % of the inlet flux
    by the outlet), which is how the stagnant slab around the wing forms. The
    tunnel walls, symmetry plane and wing carry no net flux, so the exact flux
    through every plane is u_inf* times the plane area.
    """
    n_planes = _batch_size(cfg, "integral_planes")
    n_points = _batch_size(cfg, "integral_points")
    weight = float(cfg.custom.loss_weights.get("integral_continuity", 0.0))
    if n_planes <= 0 or n_points <= 0 or weight <= 0.0:
        return
    geo = case.geometry
    tb = geo.tunnel_bounds
    x_pos = Symbol("x_pos")
    plane = Plane((x_pos, tb.y_min, tb.z_min), (x_pos, tb.y_max, tb.z_max), 1)
    area = (tb.y_max - tb.y_min) * (tb.z_max - tb.z_min)
    flux = case.scales.inflow_star[0] * area
    margin = 0.02 * (tb.x_max - tb.x_min)

    def in_fluid(invar: Dict[str, np.ndarray], params: Dict[str, np.ndarray]) -> np.ndarray:
        return np.greater(geo.fluid.sdf(invar, params)["sdf"], 0.0)

    domain.add_constraint(
        IntegralBoundaryConstraint(
            nodes=nodes,
            geometry=plane,
            outvar={"normal_dot_vel": flux},
            batch_size=n_planes,
            integral_batch_size=n_points,
            criteria=in_fluid,
            # loss = weight * sum_planes (relative flux error)^2
            lambda_weighting={"normal_dot_vel": weight / flux**2},
            parameterization={x_pos: (tb.x_min + margin, tb.x_max - margin)},
            batch_per_epoch=int(cfg.custom.sampling.batch_per_epoch),
        ),
        "integral_continuity",
    )
    logger.info(
        "Integral continuity: %d planes x %d points per step, x in [%.2f, %.2f], flux target %.4f, weight %.3g",
        n_planes, n_points, tb.x_min + margin, tb.x_max - margin, flux, weight,
    )


# --------------------------------------------------------------------------- #
# Monitors (convergence history written to monitors/*.csv + TensorBoard)
# --------------------------------------------------------------------------- #
def _force_metrics(case: WingCase) -> Dict[str, object]:
    """Pressure-force coefficients from the sampled wing surface.

    F = sum(-p n dA)  (n = outward normal of the body), converted with
    C = F_solver * p_scale * L^2 / (q_inf * S_ref_modelled).
    """
    geo, scales = case.geometry, case.scales
    s_modelled = geo.dims.ref_area * (0.5 if geo.half_model else 1.0)
    factor = scales.pressure * scales.length**2 / (scales.conditions.dynamic_pressure * s_modelled)
    alpha = scales.conditions.alpha
    ca, sa = math.cos(alpha), math.sin(alpha)

    def _force(var: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pa = -var["p"] * var["area"]
        return (
            torch.sum(pa * var["normal_x"]),
            torch.sum(pa * var["normal_y"]),
            torch.sum(pa * var["normal_z"]),
        )

    def cl_p(var: Dict[str, torch.Tensor]) -> torch.Tensor:
        fx, _, fz = _force(var)
        return factor * (-fx * sa + fz * ca)

    def cd_p(var: Dict[str, torch.Tensor]) -> torch.Tensor:
        fx, _, fz = _force(var)
        return factor * (fx * ca + fz * sa)

    def cp_min(var: Dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.min(scales.pressure * var["p"]) / scales.conditions.dynamic_pressure

    return {"CL_pressure": cl_p, "CD_pressure": cd_p, "Cp_min": cp_min}


def add_monitors(domain: Domain, nodes: List[Node], case: WingCase, cfg: DictConfig) -> None:
    if not bool(cfg.custom.monitors.enabled):
        return
    geo = case.geometry
    n = _batch_size(cfg, "monitor")

    surface = geo.wing.sample_boundary(n, criteria=geo.criteria.wing)
    domain.add_monitor(
        PointwiseMonitor(
            invar={k: surface[k] for k in ("x", "y", "z", "normal_x", "normal_y", "normal_z", "area")},
            output_names=["p"],
            metrics=_force_metrics(case),
            nodes=nodes,
        )
    )

    bounds = geo.near_field_bounds.as_sympy_bounds() if geo.near_field_bounds else None
    interior = geo.fluid.sample_interior(n, bounds=bounds)
    residual_keys = ["continuity", "momentum_x", "momentum_y", "momentum_z"]
    domain.add_monitor(
        PointwiseMonitor(
            invar={k: interior[k] for k in ("x", "y", "z")},
            output_names=residual_keys,
            metrics={
                f"mean_abs_{k}": (lambda var, key=k: torch.mean(torch.abs(var[key])))
                for k in residual_keys
            },
            nodes=nodes,
            requires_grad=True,
        )
    )


# --------------------------------------------------------------------------- #
# Inferencers (periodic .vtp dumps for ParaView)
# --------------------------------------------------------------------------- #
def _midspan_slice(case: WingCase, resolution: Tuple[int, int]) -> Dict[str, np.ndarray]:
    geo = case.geometry
    tb = geo.tunnel_bounds
    y_station = 0.5 * (geo.wing_bounds.y_min + geo.wing_bounds.y_max) if not geo.half_model else 0.5 * geo.wing_bounds.y_max
    nx, nz = int(resolution[0]), int(resolution[1])
    xs = np.linspace(tb.x_min, tb.x_max, nx)
    zs = np.linspace(tb.z_min, tb.z_max, nz)
    X, Z = np.meshgrid(xs, zs, indexing="ij")
    invar = {
        "x": X.reshape(-1, 1),
        "y": np.full((X.size, 1), y_station),
        "z": Z.reshape(-1, 1),
    }
    inside_fluid = geo.fluid.sdf(invar, params={})["sdf"].reshape(-1) > 0.0
    return {k: v[inside_fluid] for k, v in invar.items()}


def add_inferencers(domain: Domain, nodes: List[Node], case: WingCase, cfg: DictConfig) -> None:
    if not bool(cfg.custom.inferencers.enabled):
        return
    geo = case.geometry
    n = _batch_size(cfg, "inferencer")
    outputs = ["u", "v", "w", "p"]

    surface = geo.wing.sample_boundary(n, criteria=geo.criteria.wing)
    domain.add_inferencer(
        PointwiseInferencer(
            nodes=nodes,
            invar={k: surface[k] for k in ("x", "y", "z")},
            output_names=outputs,
            batch_size=n,
        ),
        "wing_surface",
    )
    domain.add_inferencer(
        PointwiseInferencer(
            nodes=nodes,
            invar=_midspan_slice(case, tuple(cfg.custom.inferencers.slice_resolution)),
            output_names=outputs,
            batch_size=n,
        ),
        "midspan_slice",
    )


# --------------------------------------------------------------------------- #
# Domain factory
# --------------------------------------------------------------------------- #
def build_training_domain(
    case: WingCase,
    cfg: DictConfig,
    flow_net: Arch,
    name: str,
    nu_multiplier: float = 1.0,
    *,
    wing_mode: str = "no_slip",
    wing_weight: Optional[float] = None,
    freestream_volume: bool = False,
    freestream_volume_weight: float = 2.0,
) -> Domain:
    nodes = make_nodes(flow_net, case.scales, nu_multiplier=nu_multiplier)
    domain = Domain(name=name)
    add_constraints(
        domain,
        nodes,
        case,
        cfg,
        wing_mode=wing_mode,
        wing_weight=wing_weight,
        freestream_volume=freestream_volume,
        freestream_volume_weight=freestream_volume_weight,
    )
    add_monitors(domain, nodes, case, cfg)
    add_inferencers(domain, nodes, case, cfg)
    return domain


def _escape_cfg(cfg: DictConfig) -> DictConfig:
    return cfg.custom.get("local_minima_escape") or OmegaConf.create({})


def _overwrite_config_snapshot(cfg: DictConfig, paths: ExperimentPaths) -> None:
    """Force-update `config_snapshot.yaml` (unlike resume=True which writes a sidecar)."""
    try:
        container = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=False)
    except Exception:
        container = OmegaConf.to_container(cfg, resolve=False)
    if isinstance(container, dict):
        container.pop("hydra", None)
    OmegaConf.save(OmegaConf.create(container), paths.config_snapshot)


def build_stage_plan(
    case: WingCase,
    cfg: DictConfig,
    flow_net: Arch,
) -> List[Tuple[int, Domain, Optional[str]]]:
    """Ordered (max_steps, domain, post_hook_name) stages for SequentialSolver.

    Order: optional freestream_start warmup -> wing_homotopy -> main / curriculum.
    `post_hook_name` is run *after* that stage finishes (e.g. fold residual shift).
    """
    escape = _escape_cfg(cfg)
    fs = escape.get("freestream_start") or {}
    wh = escape.get("wing_homotopy") or {}
    stages: List[Tuple[int, Domain, Optional[str]]] = []

    if bool(fs.get("enabled", False)):
        fs_mode_plan = str(fs.get("mode", "")).lower()
        known_fs = {"warmup_constraint", "init_bias", "residual_shift"}
        if fs_mode_plan not in known_fs:
            logger.warning(
                "freestream_start.enabled=true but mode=%r is unknown (expected one of %s) — "
                "no freestream_start stage/init will run",
                fs.get("mode"),
                sorted(known_fs),
            )
        elif fs_mode_plan == "warmup_constraint":
            steps = int(fs.get("steps") or 0)
            if steps > 0:
                stages.append(
                    (
                        steps,
                        build_freestream_warmup_domain(
                            case,
                            cfg,
                            flow_net,
                            name="escape_freestream_warmup",
                            weight=float(fs.get("weight", 2.0)),
                            include_wing_slip=bool(fs.get("warmup_include_wing_slip", False)),
                        ),
                        None,
                    )
                )
                logger.info(
                    "Stage escape_freestream_warmup: %d steps (supervised freestream only; no wing_no_slip / no PDE)",
                    steps,
                )
            else:
                logger.warning("freestream_start.mode=warmup_constraint but steps<=0 — skipping warmup stage")

    if bool(wh.get("enabled", False)):
        slip_steps = int(wh.get("slip_steps") or 0)
        if slip_steps > 0:
            stages.append(
                (
                    slip_steps,
                    build_training_domain(
                        case,
                        cfg,
                        flow_net,
                        name="escape_wing_slip",
                        wing_mode="slip",
                        wing_weight=float(wh.get("slip_weight", 2.0)),
                    ),
                    "enable_hard_no_slip",
                )
            )
            logger.info("Stage escape_wing_slip: %d steps (n·u*=0)", slip_steps)
        ramp = int(wh.get("noslip_ramp_steps") or 0)
        if ramp > 0:
            stages.append(
                (
                    ramp,
                    build_training_domain(
                        case,
                        cfg,
                        flow_net,
                        name="escape_wing_noslip_ramp",
                        wing_mode="no_slip",
                        wing_weight=float(wh.get("noslip_ramp_weight", 0.5)),
                    ),
                    None,
                )
            )
            logger.info("Stage escape_wing_noslip_ramp: %d steps (weak no-slip)", ramp)

    curriculum = cfg.custom.curriculum
    main_steps = int(cfg.training.max_steps)
    if bool(curriculum.enabled):
        for i, m in enumerate(float(v) for v in curriculum.nu_multipliers):
            stages.append(
                (
                    main_steps,
                    build_training_domain(
                        case, cfg, flow_net, name=f"stage_{i:02d}_nu_x{m:g}", nu_multiplier=m
                    ),
                    None,
                )
            )
        logger.info(
            "Curriculum: %d stages x %d steps, multipliers=%s",
            len(list(curriculum.nu_multipliers)),
            main_steps,
            list(curriculum.nu_multipliers),
        )
    else:
        stages.append(
            (
                main_steps,
                build_training_domain(case, cfg, flow_net, name="wing_flow"),
                None,
            )
        )

    # Timed residual_shift: full physics with Key output offset, then fold into bias.
    if bool(fs.get("enabled", False)) and str(fs.get("mode", "")).lower() == "residual_shift":
        steps = fs.get("steps", None)
        if steps is not None and int(steps) > 0:
            if not any(d.name == "escape_residual_shift" for _, d, _ in stages):
                stages.insert(
                    0,
                    (
                        int(steps),
                        build_training_domain(case, cfg, flow_net, name="escape_residual_shift"),
                        "fold_residual_shift",
                    ),
                )
                logger.info(
                    "Stage escape_residual_shift: %d steps (u = u_inf + du) then fold u_inf into bias",
                    int(steps),
                )
        else:
            logger.info(
                "residual_shift permanent (steps<=0/null): Key offset stays active; evaluate reads residual_shift_active"
            )

    return stages


# --------------------------------------------------------------------------- #
# Graceful stop (Ctrl+C / SIGTERM): finish the current step, then checkpoint
# --------------------------------------------------------------------------- #
class GracefulStop:
    """First Ctrl+C -> stop after the current step and save; second -> abort."""

    def __init__(self) -> None:
        self.requested = False
        signal.signal(signal.SIGINT, self._handler)
        signal.signal(signal.SIGTERM, self._handler)

    def _handler(self, signum: int, frame) -> None:  # noqa: ANN001
        if self.requested:
            raise KeyboardInterrupt
        self.requested = True
        logger.warning(
            "Stop requested - finishing the current step and saving a checkpoint "
            "(press Ctrl+C again to abort without saving)"
        )

    def __call__(self) -> bool:
        return self.requested


def _current_step(solver: Solver, paths: ExperimentPaths) -> Optional[int]:
    """Step of the last executed iteration (Modulus keeps it only in `step_str`)."""
    match = re.search(r"\d+", getattr(solver, "step_str", ""))
    if match is not None:
        return int(match.group())
    return step_from_modulus_dir(Path(solver.network_dir))


def _save_on_stop(solver: Solver, stop: GracefulStop, paths: ExperimentPaths) -> None:
    if not stop.requested:
        return
    step = _current_step(solver, paths)
    if step is None:
        logger.warning("Could not determine the current step - no extra Modulus checkpoint saved")
        return
    solver.save_checkpoint(step)
    logger.info("Modulus checkpoint saved at step %d", step)


# --------------------------------------------------------------------------- #
# Experiment integration: milestone checkpoints + TensorBoard sub-folder
# --------------------------------------------------------------------------- #
class _TensorboardSubdirWriter(SummaryWriter):
    """Modulus builds `SummaryWriter(log_dir=network_dir)`; redirect to `<network_dir>/tensorboard`."""

    def __init__(self, log_dir: Optional[str] = None, **kwargs) -> None:  # noqa: ANN003
        if log_dir is not None:
            log_dir = os.path.join(log_dir, "tensorboard")
            os.makedirs(log_dir, exist_ok=True)
        super().__init__(log_dir=log_dir, **kwargs)


modulus_trainer.SummaryWriter = _TensorboardSubdirWriter


class MilestoneSaver:
    """Writes `train/checkpoints/<stage_>step_XXXXXX.pt` every `freq` steps."""

    def __init__(self, flow_net: Arch, paths: ExperimentPaths, freq: int, extra: Dict[str, object]) -> None:
        self.flow_net = flow_net
        self.paths = paths
        self.freq = int(freq)
        self.extra = extra

    def on_checkpoint(self, step: int, stage: Optional[str]) -> None:
        if self.freq <= 0 or step <= 0 or step % self.freq != 0:
            return
        path = self.paths.checkpoints / milestone_name(step, stage)
        if path.exists():
            return
        save_milestone(self.flow_net, path, step, {**self.extra, "stage": stage})
        logger.info("Milestone checkpoint saved: %s", path.relative_to(self.paths.root))

    def save_final(self, step: Optional[int], stage: Optional[str]) -> Path:
        path = self.paths.checkpoints / FINAL_CHECKPOINT
        save_milestone(self.flow_net, path, step if step is not None else -1, {**self.extra, "stage": stage})
        logger.info("Final checkpoint saved: %s (step %s)", path.relative_to(self.paths.root), step)
        return path


class _MilestoneMixin:
    milestone_saver: Optional[MilestoneSaver] = None

    def _stage_name(self) -> Optional[str]:
        return self.domain.name if isinstance(self, SequentialSolver) else None  # type: ignore[attr-defined]

    def save_checkpoint(self, step: int) -> None:  # type: ignore[override]
        super().save_checkpoint(step)  # type: ignore[misc]
        if self.milestone_saver is not None:
            self.milestone_saver.on_checkpoint(step, self._stage_name())


class ExperimentSolver(_MilestoneMixin, Solver):
    pass


class ExperimentSequentialSolver(_MilestoneMixin, SequentialSolver):
    """SequentialSolver with *per-stage* `max_steps`.

    Modulus-Sym 1.8 stores domains as `(n_repeats, Domain)` and always runs
    `cfg.training.max_steps` inside each `_train_loop`. Here the tuple means
    `(max_steps, Domain)` with a single pass per stage, and `self.max_steps`
    is updated before every loop. Optional `stage_hooks[domain_name]` callables
    run after that stage finishes (fold residual shift, re-enable hard no-slip).
    """

    stage_hooks: Dict[str, object]
    stage_diag: Optional[object]

    def __init__(
        self,
        cfg: DictConfig,
        domains: List[Tuple[int, Domain]],
        stage_hooks: Optional[Dict[str, object]] = None,
        stage_diag=None,  # noqa: ANN001
        custom_update_operation=None,  # noqa: ANN001
    ) -> None:
        self._stage_max_steps = [int(n) for n, _ in domains]
        domains_once = [(1, d) for _, d in domains]
        super().__init__(cfg, domains_once, custom_update_operation=custom_update_operation)
        self.stage_hooks = dict(stage_hooks or {})
        self.stage_diag = stage_diag

    def solve(self, sigterm_handler=None) -> None:  # noqa: ANN001
        if self.cfg.run_mode != "train":
            return super().solve(sigterm_handler=sigterm_handler)

        from modulus.sym.distributed.manager import DistributedManager

        if DistributedManager().rank == 0:
            os.makedirs(self._network_dir, exist_ok=True)

        for domain_index in range(self.domain_index, len(self.domains)):
            self.domain_index = domain_index
            self.iteration_index = 0
            self.save_iteration_step()
            steps = self._stage_max_steps[domain_index]
            self.max_steps = int(steps)
            stage_dir = Path(self.network_dir)
            stage_dir.mkdir(parents=True, exist_ok=True)
            # Mid-stage resume: keep existing flow_network + optim in this stage dir.
            # First entry into a later stage (no optim yet): copy weights from previous stage.
            optim_path = stage_dir / "optim_checkpoint.0.pth"
            model_path = stage_dir / "flow_network.0.pth"
            resuming_stage = optim_path.is_file()
            if domain_index > 0 and not resuming_stage:
                prev_name = self.domains[domain_index - 1][1].name
                prev_dir = Path(self._network_dir) / prev_name
                src_ckpt = prev_dir / "flow_network.0.pth"
                if src_ckpt.is_file():
                    shutil.copy2(src_ckpt, model_path)
                    logger.info(
                        "Carried weights %s -> %s for continuous multi-stage training",
                        src_ckpt.relative_to(Path(self._network_dir).parent),
                        model_path.relative_to(Path(self._network_dir).parent),
                    )
            elif resuming_stage:
                logger.info(
                    "Resuming stage %s from existing optim checkpoint (not re-copying previous stage)",
                    self.domain.name,
                )
            # initial_step is overwritten inside _train_loop via load_network(); leave default.
            logger.info(
                "Solving for Domain %s | max_steps=%d (stage %d/%d) | constraints=%s",
                self.domain.name,
                self.max_steps,
                domain_index + 1,
                len(self.domains),
                sorted(self.domain.constraints.keys()),
            )
            if callable(self.stage_diag):
                self.stage_diag(self.domain.name, "before", self)
            self._train_loop(sigterm_handler)
            # Ctrl+C / SIGTERM: finish this stage's loop but do NOT advance to the next domain.
            if callable(sigterm_handler) and sigterm_handler():
                logger.warning(
                    "Stop requested — staying on stage %s (current_step=%d %d); "
                    "next resume will continue this stage, not jump ahead",
                    self.domain.name,
                    self.domain_index,
                    self.iteration_index,
                )
                self.save_iteration_step()
                break
            if callable(self.stage_diag):
                self.stage_diag(self.domain.name, "after", self)
            hook = self.stage_hooks.get(self.domain.name)
            if callable(hook):
                hook()
            if self.custom_update_operation is not None:
                self.custom_update_operation()


def _tidy_tensorboard(paths: ExperimentPaths) -> None:
    """Fallback: move stray event files (written before the patch) into tensorboard/."""
    for ev in paths.train.glob("events.out.tfevents.*"):
        shutil.move(str(ev), str(paths.tensorboard / ev.name))


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def _verify_init_bias_rmse(flow_net: Arch, case: WingCase, limit_m_s: float = 0.5) -> float:
    """Forward check after init_bias: fluid RMSE(u - u_inf) in SI must be < limit_m_s."""
    stats = log_field_diagnostics(flow_net, case, "init_bias step0")
    rmse = float(stats["fluid_vel_rmse_vs_inf"])
    if rmse >= limit_m_s:
        logger.warning("init_bias verification FAILED: fluid RMSE=%.3f m/s (limit %.3f)", rmse, limit_m_s)
    else:
        logger.info("init_bias verification OK: fluid RMSE=%.3f m/s (< %.3f)", rmse, limit_m_s)
    return rmse


@modulus.sym.main(config_path="conf", config_name="config")
def run(cfg: ModulusConfig) -> None:
    stop = GracefulStop()
    exp_cfg = cfg.custom.experiment
    paths = ExperimentPaths.from_run_dir(os.getcwd())  # Hydra already chdir'ed into the run dir
    paths.make_train_dirs()
    setup_run_logging(paths.root / "train.log")
    resume = bool(exp_cfg.resume)
    snapshot = write_config_snapshot(cfg, paths, resume=resume)
    logger.info("Experiment directory: %s (%s)", paths.root, "resume" if resume else "new run")
    logger.info("Config snapshot: %s", snapshot.name)

    save_network_freq = int(cfg.training.save_network_freq)
    milestone_freq = int(exp_cfg.save_milestone_freq)
    if milestone_freq > 0 and milestone_freq % save_network_freq != 0:
        logger.warning(
            "save_milestone_freq=%d is not a multiple of training.save_network_freq=%d - milestones are only "
            "written at Modulus checkpoint steps",
            milestone_freq,
            save_network_freq,
        )

    case = build_case(cfg)
    logger.info("Re based on chord: %.3e", case.reynolds)
    names = ("interior", "interior_near", "inlet", "outlet", "walls", "symmetry", "wing", "monitor", "inferencer")
    logger.info(
        "Batch sizes (x%.3g): %s",
        float(cfg.batch_size.get("multiplier", 1.0)),
        ", ".join(f"{n}={_batch_size(cfg, n)}" for n in names),
    )
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        logger.info("GPU: %s, free VRAM %.2f / %.2f GB", torch.cuda.get_device_name(0), free / 1e9, total / 1e9)

    input_bounds = case.geometry.tunnel_bounds if bool(cfg.custom.tunnel.normalise_network_inputs) else None
    escape = _escape_cfg(cfg)
    fs = escape.get("freestream_start") or {}
    wh = escape.get("wing_homotopy") or {}
    fs_mode = str(fs.get("mode", "")).lower() if bool(fs.get("enabled", False)) else ""
    if bool(fs.get("enabled", False)) and fs_mode not in {"warmup_constraint", "init_bias", "residual_shift"}:
        logger.warning(
            "freestream_start.mode=%r is not recognized — init_bias / residual_shift / warmup will NOT run",
            fs.get("mode"),
        )

    # residual_shift: Key output shift so the MLP learns du; evaluate uses checkpoint meta.
    output_shift = network_output_shift(cfg, case.scales)
    residual_shift_active = False
    if fs_mode == "residual_shift":
        output_shift = case.scales.inflow_star
        cfg.custom.network.freestream_offset = True
        residual_shift_active = True
        steps_rs = fs.get("steps", None)
        if steps_rs is None or int(steps_rs) <= 0:
            logger.info("residual_shift: permanent Key offset (steps<=0); residual_shift_active=True in checkpoints")
        else:
            logger.info("residual_shift: timed Key offset for %d steps, then bias fold", int(steps_rs))

    # init_bias should not also use Key freestream_offset (bias alone sets u_inf).
    if fs_mode == "init_bias" and bool(cfg.custom.network.get("freestream_offset", False)):
        logger.warning(
            "init_bias with freestream_offset=true: disabling Key shift so bias alone sets u_inf "
            "(evaluate architecture unchanged — freestream_offset stays false after snapshot refresh)"
        )
        cfg.custom.network.freestream_offset = False
        output_shift = None

    distance_net = (
        fit_wall_distance(case.geometry.mesh, case.geometry.tunnel_bounds, case.geometry.wing.sdf)
        if hard_no_slip_enabled(cfg)
        else None
    )
    flow_net = make_flow_network(
        cfg,
        input_bounds=input_bounds,
        output_shift=output_shift,
        distance_net=distance_net,
    )
    if torch.cuda.is_available():
        flow_net.cuda()

    # Hard no-slip on the wall fights freestream warmup / wing-slip homotopy.
    if hard_no_slip_enabled(cfg) and (
        fs_mode == "warmup_constraint" or bool(wh.get("enabled", False))
    ):
        set_hard_no_slip_enforced(flow_net, False)
        logger.info(
            "Hard no-slip factor disabled for freestream warmup / wing_homotopy "
            "(re-enabled after slip stage, or after warmup if no homotopy)"
        )

    if fs_mode == "init_bias":
        if resume:
            logger.info("init_bias skipped on resume (weights already trained)")
        else:
            apply_freestream_init_bias(
                flow_net,
                case.scales.inflow_star,
                float(fs.get("bias_weight_scale", 0.01)),
                assume_no_output_shift=True,
            )
            _verify_init_bias_rmse(flow_net, case, limit_m_s=0.5)

    _overwrite_config_snapshot(cfg, paths)

    inflow_list = [float(v) for v in case.scales.inflow_star]
    ckpt_extra: Dict[str, object] = {
        "arch": OmegaConf.to_container(cfg.arch.fully_connected, resolve=True),
        "stl_path": str(cfg.custom.geometry.stl_path),
        "experiment": paths.root.name,
        "inflow_star": inflow_list,
    }
    # Only stamp residual_shift_active when that mode is in use. Writing False for every
    # freestream_offset run made evaluate.py drop the Key +u_inf shift (run_010).
    if fs_mode == "residual_shift":
        ckpt_extra["residual_shift_active"] = bool(residual_shift_active)
    milestones = MilestoneSaver(flow_net, paths, milestone_freq, extra=ckpt_extra)

    stage_plan = build_stage_plan(case, cfg, flow_net)
    logger.info(
        "Stage plan: %s",
        [(d.name, steps, sorted(d.constraints.keys()), hook) for steps, d, hook in stage_plan],
    )
    hooks: Dict[str, object] = {}

    def _fold_shift() -> None:
        nonlocal residual_shift_active
        probe = case.geometry.fluid.sample_interior(2048)
        pts = np.concatenate([probe["x"], probe["y"], probe["z"]], axis=1)
        folded, max_diff = fold_output_shift_into_bias(flow_net, probe_pts_star=pts, atol=1e-5)
        if folded:
            residual_shift_active = False
            ckpt_extra["residual_shift_active"] = False
            cfg.custom.network.freestream_offset = False
            _overwrite_config_snapshot(cfg, paths)
            # Modulus already wrote flow_network.0.pth *before* this hook. Rewrite it
            # so the SequentialSolver weight carry into the next stage loads the
            # folded bias / zeroed output_scales_tensor (not the pre-fold shift).
            stage_ckpt = paths.train / "escape_residual_shift" / "flow_network.0.pth"
            stage_ckpt.parent.mkdir(parents=True, exist_ok=True)
            torch.save(flow_net.state_dict(), stage_ckpt)
            logger.info(
                "Updated config_snapshot after residual_shift fold "
                "(freestream_offset=false, residual_shift_active=false, max_abs_diff=%.3e); "
                "rewrote %s",
                max_diff,
                stage_ckpt.relative_to(paths.root),
            )

    def _enable_hn() -> None:
        set_hard_no_slip_enforced(flow_net, True)

    for _steps, dom, hook_name in stage_plan:
        if hook_name == "fold_residual_shift":
            hooks[dom.name] = _fold_shift
        elif hook_name == "enable_hard_no_slip":
            hooks[dom.name] = _enable_hn
    # If warmup runs without a later slip stage, re-enable hard no-slip after warmup.
    has_slip = any(d.name == "escape_wing_slip" for _, d, _ in stage_plan)
    if (
        hard_no_slip_enabled(cfg)
        and any(d.name == "escape_freestream_warmup" for _, d, _ in stage_plan)
        and not has_slip
    ):
        hooks["escape_freestream_warmup"] = _enable_hn

    def _stage_diag(domain_name: str, when: str, solver: object) -> None:
        log_optimizer_lr(getattr(solver, "optimizer", None), f"{when} {domain_name}")
        log_field_diagnostics(flow_net, case, f"{when} {domain_name}")

    need_seq = len(stage_plan) > 1 or any(h is not None for *_, h in stage_plan)
    if need_seq:
        domains = [(int(steps), dom) for steps, dom, _ in stage_plan]
        logger.info(
            "Sequential training: %d stages %s",
            len(domains),
            [(d.name, s) for s, d in domains],
        )
        solver: Solver = ExperimentSequentialSolver(
            cfg, domains, stage_hooks=hooks, stage_diag=_stage_diag
        )
    else:
        steps, dom, _ = stage_plan[0]
        cfg.training.max_steps = int(steps)
        solver = ExperimentSolver(cfg, dom)
        logger.info("Single-domain training: %s constraints=%s", dom.name, sorted(dom.constraints.keys()))
        log_field_diagnostics(flow_net, case, f"before {dom.name}")
    solver.milestone_saver = milestones  # type: ignore[attr-defined]

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    try:
        solver.solve(sigterm_handler=stop)
        _save_on_stop(solver, stop, paths)
    finally:
        stage = solver._stage_name() if isinstance(solver, _MilestoneMixin) else None  # type: ignore[attr-defined]
        if not need_seq:
            log_optimizer_lr(getattr(solver, "optimizer", None), f"after {stage_plan[0][1].name}")
            log_field_diagnostics(flow_net, case, f"after {stage_plan[0][1].name}")
        milestones.save_final(_current_step(solver, paths), stage)
        _tidy_tensorboard(paths)

    if torch.cuda.is_available():
        logger.info(
            "Peak GPU memory: allocated %.2f GB, reserved %.2f GB",
            torch.cuda.max_memory_allocated() / 1e9,
            torch.cuda.max_memory_reserved() / 1e9,
        )
    project_root = Path(to_absolute_path(".")).resolve()
    rel_root = paths.root.relative_to(project_root) if paths.root.is_relative_to(project_root) else paths.root
    logger.info(
        "Done. Evaluate with:  python evaluate.py run_dir=%s   |   resume with:  python train.py "
        "custom.experiment.resume=true custom.experiment.resume_dir=%s",
        rel_root,
        rel_root,
    )


if __name__ == "__main__":
    run()
