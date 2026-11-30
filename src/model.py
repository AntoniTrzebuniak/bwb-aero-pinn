"""PDE nodes (steady incompressible 3D Navier-Stokes) and the flow network.

The network is a fully connected MLP  [x, y, z] -> [u, v, w, p]  configured
from `cfg.arch.fully_connected` (6 x 256, SiLU by default). The PDE system is
the Modulus-Sym `NavierStokes` node set with `time=False, dim=3`, evaluated
with the viscosity / density expressed in solver units (see `FlowScales`).
"""

from __future__ import annotations

import logging
from typing import List, Optional, Sequence

from omegaconf import DictConfig

from modulus.sym.eq.pdes.basic import NormalDotVec
from modulus.sym.eq.pdes.navier_stokes import NavierStokes
from modulus.sym.hydra import instantiate_arch
from modulus.sym.key import Key
from modulus.sym.models.arch import Arch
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


def make_flow_network(
    cfg: DictConfig,
    input_bounds: Optional[BoxBounds] = None,
) -> Arch:
    """Instantiate the MLP from `cfg.arch.fully_connected`.

    When `input_bounds` is given the inputs are affinely mapped onto [-1, 1]
    inside the architecture via `Key(..., scale=(shift, scale))`. The scaling
    is not part of the checkpoint, so the same bounds must be used at
    inference time (both `train.py` and `evaluate.py` go through this function).
    """
    input_keys = list(INPUT_KEYS)
    if input_bounds is not None:
        input_keys = [
            Key(name, scale=(float(center), float(max(half, 1e-12))))
            for name, center, half in zip(("x", "y", "z"), input_bounds.center, input_bounds.half_extent)
        ]
    net = instantiate_arch(
        input_keys=input_keys,
        output_keys=OUTPUT_KEYS,
        cfg=cfg.arch.fully_connected,
    )
    if input_bounds is not None:
        logger.info(
            "Network input scaling: center=%s, half-extent=%s",
            [round(c, 4) for c in input_bounds.center],
            [round(h, 4) for h in input_bounds.half_extent],
        )
    n_params = sum(p.numel() for p in net.parameters())
    logger.info(
        "Flow network: %s, %d layers x %d, activation=%s, params=%d",
        cfg.arch.fully_connected.arch_type,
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
