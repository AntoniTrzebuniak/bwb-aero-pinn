"""PDE nodes (steady incompressible 3D Navier-Stokes) and the flow network.

The network is a fully connected MLP  [x, y, z] -> [u, v, w, p]  configured
from `cfg.arch.fully_connected` (6 x 256, SiLU by default). The PDE system is
the Modulus-Sym `NavierStokes` node set with `time=False, dim=3`, evaluated
with the viscosity / density expressed in solver units (see `FlowScales`).
"""

from __future__ import annotations

import logging
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import trimesh
from omegaconf import DictConfig
from scipy.spatial import cKDTree
from torch import Tensor, nn

from modulus.sym.eq.pdes.basic import NormalDotVec
from modulus.sym.eq.pdes.navier_stokes import NavierStokes
from modulus.sym.hydra import instantiate_arch
from modulus.sym.key import Key
from modulus.sym.models.activation import Activation
from modulus.sym.models.arch import Arch
from modulus.sym.models.fourier_net import FourierNetArch
from modulus.sym.models.fully_connected import FullyConnectedArch
from modulus.sym.node import Node

from src.geometry import BoxBounds
from src.physics import FlowScales

logger = logging.getLogger(__name__)

INPUT_KEYS: List[Key] = [Key("x"), Key("y"), Key("z")]
OUTPUT_KEYS: List[Key] = [Key("u"), Key("v"), Key("w"), Key("p")]
FLOW_NETWORK_NAME = "flow_network"


def make_pde_nodes(scales: FlowScales, nu_multiplier: float = 1.0) -> List[Node]:
    """Navier-Stokes residual nodes + n.u helper used for slip walls.

    `nu_multiplier` > 1 artificially lowers the Reynolds number; it is used by
    the optional curriculum (Reynolds continuation).
    """
    nu_star = scales.nu_star * float(nu_multiplier)
    navier_stokes = NavierStokes(nu=nu_star, rho=scales.rho_star, dim=3, time=False)
    normal_dot_vel = NormalDotVec(["u", "v", "w"])
    logger.info(
        "PDE nodes: steady incompressible NS, nu*=%.4e (x%.1f), rho*=%.3f, Re_eff=%.3e",
        nu_star,
        nu_multiplier,
        scales.rho_star,
        1.0 / nu_star,
    )
    return navier_stokes.make_nodes() + normal_dot_vel.make_nodes()


class WallDistanceNet(nn.Module):
    """Small frozen MLP approximating the unsigned distance to the body (solver units).

    Smooth (SiLU) and therefore twice differentiable, which the hard no-slip
    factor needs inside the Navier-Stokes residuals.
    """

    def __init__(self, bounds: BoxBounds, width: int = 128, depth: int = 4, clip: float = 0.5) -> None:
        super().__init__()
        self.register_buffer("center", torch.tensor(bounds.center, dtype=torch.float32))
        self.register_buffer("half_extent", torch.tensor([max(h, 1e-6) for h in bounds.half_extent], dtype=torch.float32))
        self.register_buffer("clip", torch.tensor(float(clip)))
        layers: List[nn.Module] = []
        n_in = 3
        for _ in range(depth):
            layers += [nn.Linear(n_in, width), nn.SiLU()]
            n_in = width
        layers.append(nn.Linear(n_in, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, xyz: Tensor) -> Tensor:
        return self.net((xyz - self.center) / self.half_extent)


def fit_wall_distance(
    mesh: trimesh.Trimesh,
    region: BoxBounds,
    body_sdf: Callable[[Dict[str, np.ndarray], Dict[str, np.ndarray]], Dict[str, np.ndarray]],
    clip: float = 0.5,
    steps: int = 8000,
    seed: int = 0,
) -> WallDistanceNet:
    """Fit `WallDistanceNet` to the signed wall distance clipped to [-clip, clip] (solver units).

    The magnitude comes from a KD-tree on dense surface samples, the sign from
    the body SDF (`Tessellation.sdf`, positive inside the solid); the target is
    positive in the fluid. A signed distance is smooth through the wall, an
    unsigned one has a kink there that a smooth MLP cannot represent.
    """
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    surface, face_idx = trimesh.sample.sample_surface(mesh, 400_000, seed=seed)
    tree = cKDTree(surface)
    lo, hi = np.asarray(region.lower), np.asarray(region.upper)
    shell_lo = np.maximum(np.asarray(mesh.bounds[0]) - clip, lo)
    shell_hi = np.minimum(np.asarray(mesh.bounds[1]) + clip, hi)
    sel = rng.choice(len(surface), 200_000, replace=False)
    jitter = rng.normal(0.0, 0.02, (len(sel), 1)) * mesh.face_normals[face_idx[sel]]
    pts = np.vstack([
        rng.uniform(lo, hi, (100_000, 3)),
        rng.uniform(shell_lo, shell_hi, (200_000, 3)),
        surface[sel] + jitter,
    ])
    magnitude = tree.query(pts)[0]
    inside = body_sdf({"x": pts[:, 0:1], "y": pts[:, 1:2], "z": pts[:, 2:3]}, {})["sdf"].reshape(-1) > 0.0
    dist = np.clip(np.where(inside, -magnitude, magnitude), -clip, clip)
    model = WallDistanceNet(region, clip=clip).cuda() if torch.cuda.is_available() else WallDistanceNet(region, clip=clip)
    dev = next(model.parameters()).device
    X = torch.tensor(pts, dtype=torch.float32, device=dev)
    Y = torch.tensor(dist[:, None], dtype=torch.float32, device=dev)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    near_w = 1.0 + 9.0 * (Y.abs() < 0.1).float()  # accuracy matters at the wall
    for _ in range(steps):
        idx = torch.randint(0, X.shape[0], (16384,), device=dev)
        loss = (near_w[idx] * (model(X[idx]) - Y[idx]) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        pred = model(X).squeeze(1)
        err = (pred - Y.squeeze(1)).abs()
        near = Y.squeeze(1).abs() < 0.1
        surf = torch.tensor(surface[rng.choice(len(surface), 50_000, replace=False)], dtype=torch.float32, device=dev)
        on_surface = model(surf).abs()
    logger.info(
        "Wall-distance net: mean |err| %.2e (|d|<0.1: %.2e), on surface: mean %.2e / p99 %.2e / max %.2e",
        float(err.mean()), float(err[near].mean()), float(on_surface.mean()),
        float(on_surface.quantile(0.99)), float(on_surface.max()),
    )
    for p in model.parameters():
        p.requires_grad_(False)
    return model.cpu()


class HardNoSlipArch(FullyConnectedArch):
    """MLP whose velocities are multiplied by f(d) = tanh(d / delta), d = distance to the body.

    u = v = w = 0 holds on the wall by construction, so the optimiser can no
    longer satisfy no-slip by stopping the flow in a thick region around the
    wing (the stagnant slab of runs 001-009). The distance net is a frozen
    submodule, so it is saved and restored with the flow network weights.

    `enforce_no_slip` can be toggled off during a wing-slip homotopy stage
    (otherwise hard u=0 on the wall makes n·u=0 trivial and useless).
    """

    def __init__(self, *args, distance_net: WallDistanceNet, delta: float, **kwargs) -> None:  # noqa: ANN002, ANN003
        super().__init__(*args, **kwargs)
        self.distance_net = distance_net
        self.delta = float(delta)
        self.eps = 1e-3 * float(delta)
        self.enforce_no_slip = True

    def _tensor_forward(self, x: Tensor) -> Tensor:
        out = super()._tensor_forward(x)
        if not self.enforce_no_slip:
            return out
        d = self.distance_net(x)
        f = torch.tanh((torch.sqrt(d * d + self.eps**2) - self.eps) / self.delta)
        return torch.cat([out[..., 0:3] * f, out[..., 3:4]], dim=-1)


def _final_linear(flow_net: Arch) -> nn.Linear:
    """Return the last dense layer that produces [u, v, w, p]."""
    core = getattr(flow_net, "_impl", None)
    if core is None or not hasattr(core, "final_layer"):
        raise TypeError(f"Cannot locate final linear layer on {type(flow_net).__name__}")
    layer = core.final_layer
    linear = getattr(layer, "linear", layer)
    if not hasattr(linear, "bias") or linear.bias is None or linear.bias.numel() < 4:
        raise TypeError(f"Final layer of {type(flow_net).__name__} has no usable bias")
    return linear


def _scale_final_weights(linear: nn.Linear, scale: float) -> None:
    """Shrink final dense weights; prefer `weight_g` when weight_norm is on.

    Modulus applies WeightNormLinear to hidden FC layers; the final layer is often
    a plain ``nn.Linear``. Scaling both ``weight`` and ``weight_g`` would
    double-shrink WeightNormLinear, so only one path is used.
    """
    weight_g = getattr(linear, "weight_g", None)
    if weight_g is not None:
        weight_g.mul_(scale)
    else:
        linear.weight.mul_(scale)


def apply_freestream_init_bias(
    flow_net: Arch,
    inflow_star: Sequence[float],
    weight_scale: float,
    *,
    assume_no_output_shift: bool = True,
) -> None:
    """Step-0 init: shrink final weights and set bias so the net emits free stream.

    Writes the absolute free-stream vector into the final bias in *output* space
    when there is no Key output shift. If a Key shift is present, subtracts it so
    the composed output is still u_inf (raw bias compensates). Does not change
    architecture — evaluate.py needs no special casing.
    """
    linear = _final_linear(flow_net)
    scale = float(weight_scale)
    with torch.no_grad():
        _scale_final_weights(linear, scale)
        target = torch.tensor(
            [float(inflow_star[0]), float(inflow_star[1]), float(inflow_star[2]), 0.0],
            dtype=linear.bias.dtype,
            device=linear.bias.device,
        )
        scales = getattr(flow_net, "output_scales_tensor", None)
        if scales is not None and not assume_no_output_shift:
            shift = scales[0].detach()
            target = target - shift.to(dtype=target.dtype, device=target.device)[: linear.bias.numel()]
        elif scales is not None and float(scales[0].abs().sum()) > 0.0:
            # Key shift already adds u_inf — zero velocity bias in raw space.
            shift = scales[0].detach()
            target = target - shift.to(dtype=target.dtype, device=target.device)[: linear.bias.numel()]
        linear.bias.copy_(target[: linear.bias.numel()])
    has_g = getattr(linear, "weight_g", None) is not None
    logger.info(
        "init_bias: final-layer weights x%.3g (weight_g=%s), bias set for freestream start",
        scale,
        has_g,
    )


def fold_output_shift_into_bias(
    flow_net: Arch,
    *,
    probe_pts_star: Optional[np.ndarray] = None,
    atol: float = 1e-5,
) -> Tuple[bool, float]:
    """Absorb Key output shift into the final bias and zero the shift (continuous field).

    Used when ending a timed `residual_shift` stage: u = shift + raw becomes
    u = raw' with raw' = raw + shift, by b <- b + shift/scale (handles weight_norm
    final layers that still expose `.bias`).

    Returns (folded, max_abs_diff). When `probe_pts_star` is given, evaluates the
    network before/after and asserts continuity to `atol`.
    """
    scales = getattr(flow_net, "output_scales_tensor", None)
    if scales is None:
        return False, 0.0
    shift = scales[0].detach().clone()
    if float(shift.abs().sum()) == 0.0:
        return False, 0.0

    before: Optional[Dict[str, np.ndarray]] = None
    if probe_pts_star is not None:
        from src.logging_utils import sample_network_outputs

        before = sample_network_outputs(flow_net, probe_pts_star)

    linear = _final_linear(flow_net)
    with torch.no_grad():
        # process_output: out = raw * scale + shift
        scale = scales[1].detach().clamp(min=1e-12)
        linear.bias.add_(shift[: linear.bias.numel()] / scale[: linear.bias.numel()])
        scales[0].zero_()

    max_diff = 0.0
    if before is not None and probe_pts_star is not None:
        from src.logging_utils import sample_network_outputs

        after = sample_network_outputs(flow_net, probe_pts_star)
        for key in before:
            max_diff = max(max_diff, float(np.max(np.abs(before[key] - after[key]))))
        logger.info(
            "residual_shift fold continuity: max_abs_diff=%.3e (atol=%.1e) %s",
            max_diff,
            atol,
            "OK" if max_diff < atol else "FAIL",
        )
        if max_diff >= atol:
            logger.warning(
                "residual_shift fold continuity check failed (max_abs_diff=%.3e >= %.1e)",
                max_diff,
                atol,
            )

    logger.info(
        "residual_shift fold: absorbed output shift %s into final bias; shift buffer zeroed",
        [round(float(v), 6) for v in shift.tolist()],
    )
    return True, max_diff


def set_hard_no_slip_enforced(flow_net: Arch, enabled: bool) -> None:
    """Toggle HardNoSlipArch wall factor (no-op for plain / Fourier nets)."""
    if isinstance(flow_net, HardNoSlipArch):
        flow_net.enforce_no_slip = bool(enabled)
        logger.info("Hard no-slip enforcement: %s", enabled)


def make_flow_network(
    cfg: DictConfig,
    input_bounds: Optional[BoxBounds] = None,
    output_shift: Optional[Sequence[float]] = None,
    distance_net: Optional[WallDistanceNet] = None,
) -> Arch:
    """Instantiate the MLP from `cfg.arch.fully_connected`.

    When `input_bounds` is given the inputs are affinely mapped onto [-1, 1]
    inside the architecture via `Key(..., scale=(shift, scale))`.

    When `output_shift = (u, v, w)` is given the velocity outputs become
    `shift + raw_output`, i.e. the MLP predicts the deviation from the free
    stream. Without it the untrained network outputs u ~ 0, which is an exact
    solution of the Navier-Stokes equations and of the no-slip condition, and
    training gets trapped in it (stagnant slab around the body, run_001-009).

    Neither scaling is part of the checkpoint, so train.py and evaluate.py must
    build the network with the same arguments.
    """
    input_keys = list(INPUT_KEYS)
    if input_bounds is not None:
        input_keys = [
            Key(name, scale=(float(center), float(max(half, 1e-12))))
            for name, center, half in zip(("x", "y", "z"), input_bounds.center, input_bounds.half_extent)
        ]
    output_keys = list(OUTPUT_KEYS)
    if output_shift is not None:
        output_keys = [Key(name, scale=(float(s), 1.0)) for name, s in zip(("u", "v", "w"), output_shift)]
        output_keys.append(Key("p"))
    network_cfg = cfg.custom.get("network", {}) or {}
    arch_name = str(network_cfg.get("arch", "fully_connected"))
    if arch_name == "fourier":
        if distance_net is not None:
            raise ValueError("custom.network.hard_no_slip is only implemented for arch=fully_connected")
        fc = cfg.arch.fully_connected
        freqs = [float(f) for f in network_cfg.get("fourier_frequencies", list(range(1, 25)))]
        net = FourierNetArch(
            input_keys=input_keys,
            output_keys=output_keys,
            frequencies=("axis", freqs),
            frequencies_params=("axis", freqs),
            activation_fn=Activation[str(fc.activation_fn).upper()],
            layer_size=int(fc.layer_size),
            nr_layers=int(fc.nr_layers),
            skip_connections=bool(fc.skip_connections),
            weight_norm=bool(fc.weight_norm),
        )
        logger.info("Fourier-feature network: axis frequencies %s", freqs)
    elif distance_net is not None:
        fc = cfg.arch.fully_connected
        delta = float(cfg.custom.network.get("hard_no_slip_delta", 0.05))
        net = HardNoSlipArch(
            input_keys=input_keys,
            output_keys=output_keys,
            layer_size=int(fc.layer_size),
            nr_layers=int(fc.nr_layers),
            activation_fn=Activation[str(fc.activation_fn).upper()],
            skip_connections=bool(fc.skip_connections),
            adaptive_activations=bool(fc.adaptive_activations),
            weight_norm=bool(fc.weight_norm),
            distance_net=distance_net,
            delta=delta,
        )
        logger.info("Hard no-slip: velocities x tanh(d / %.3g), d from the frozen wall-distance net", delta)
    else:
        net = instantiate_arch(
            input_keys=input_keys,
            output_keys=output_keys,
            cfg=cfg.arch.fully_connected,
        )
    if output_shift is not None:
        logger.info("Network velocity outputs offset by the free stream: %s", [round(float(s), 6) for s in output_shift])
    if input_bounds is not None:
        logger.info(
            "Network input scaling: center=%s, half-extent=%s",
            [round(c, 4) for c in input_bounds.center],
            [round(h, 4) for h in input_bounds.half_extent],
        )
    n_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    logger.info(
        "Flow network: %s, %d layers x %d, activation=%s, params=%d",
        type(net).__name__,
        cfg.arch.fully_connected.nr_layers,
        cfg.arch.fully_connected.layer_size,
        cfg.arch.fully_connected.activation_fn,
        n_params,
    )
    return net


def make_nodes(
    flow_net: Arch,
    scales: FlowScales,
    nu_multiplier: float = 1.0,
    extra_nodes: Optional[Sequence[Node]] = None,
) -> List[Node]:
    """Full node list used to unroll the computational graph."""
    nodes = make_pde_nodes(scales, nu_multiplier) + [flow_net.make_node(name=FLOW_NETWORK_NAME)]
    if extra_nodes:
        nodes += list(extra_nodes)
    return nodes


def network_output_shift(cfg: DictConfig, scales: FlowScales) -> Optional[Sequence[float]]:
    """Free-stream velocity offset for `make_flow_network`, or None if disabled."""
    network_cfg = cfg.custom.get("network", None)
    if network_cfg is None or not bool(network_cfg.get("freestream_offset", False)):
        return None
    return scales.inflow_star


def hard_no_slip_enabled(cfg: DictConfig) -> bool:
    network_cfg = cfg.custom.get("network", None)
    return network_cfg is not None and bool(network_cfg.get("hard_no_slip", False))
