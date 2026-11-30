"""Assemble a complete simulation case (flow conditions, scales, geometry)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from omegaconf import DictConfig

from modulus.sym.hydra import to_absolute_path

from src.geometry import WingGeometry, build_domain, load_wing_mesh, measure_wing
from src.physics import FlowConditions, FlowScales

logger = logging.getLogger(__name__)


@dataclass
class WingCase:
    conditions: FlowConditions
    scales: FlowScales
    geometry: WingGeometry

    @property
    def reynolds(self) -> float:
        return self.conditions.reynolds(self.geometry.dims.chord)


def build_case(cfg: DictConfig) -> WingCase:
    """Build the case from the Hydra config (paths resolved against the project root)."""
    custom = cfg.custom
    stl_path = Path(to_absolute_path(str(custom.geometry.stl_path)))

    mesh_si, source = load_wing_mesh(custom.geometry, stl_path)
    dims = measure_wing(mesh_si)
    conditions = FlowConditions.from_config(custom.fluid)
    scales = FlowScales.build(conditions, custom.nondim, chord=dims.chord, span=dims.span)

    geometry = build_domain(
        mesh_si=mesh_si,
        dims=dims,
        scales=scales,
        cfg_geom=custom.geometry,
        cfg_tunnel=custom.tunnel,
        cfg_near_field=custom.sampling.get("near_field", None),
        source=source,
    )

    logger.info(
        "Body: chord=%.4f m, span=%.4f m, S_ref=%.4f m^2 (source=%s)",
        dims.chord,
        dims.span,
        dims.ref_area,
        source,
    )
    logger.info(scales.summary(dims.chord))
    return WingCase(conditions=conditions, scales=scales, geometry=geometry)
