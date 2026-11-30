"""Flow conditions and non-dimensionalisation.

The network always works in *solver units*.  When `custom.nondim.enabled` is
true these are

    x* = x / L_ref,   u* = u / V_inf,   p* = p / (rho V_inf^2),   nu* = 1 / Re,

otherwise solver units coincide with SI units.  `FlowScales` is the single
source of truth for the conversion in both directions and is shared by the
geometry module, the PDE nodes, the training script and the evaluator.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Tuple

import numpy as np


@dataclass(frozen=True)
class FlowConditions:
    """Free-stream conditions in SI units."""

    rho: float
    nu: float
    V_inf: float
    alpha_deg: float

    @property
    def alpha(self) -> float:
        return math.radians(self.alpha_deg)

    @property
    def velocity(self) -> Tuple[float, float, float]:
        """Free-stream velocity vector (u, v, w) [m/s]."""
        return (
            self.V_inf * math.cos(self.alpha),
            0.0,
            self.V_inf * math.sin(self.alpha),
        )

    @property
    def dynamic_pressure(self) -> float:
        return 0.5 * self.rho * self.V_inf**2

    def reynolds(self, length: float) -> float:
        return self.V_inf * length / self.nu

    @classmethod
    def from_config(cls, cfg_fluid: Mapping[str, Any]) -> "FlowConditions":
        return cls(
            rho=float(cfg_fluid["rho"]),
            nu=float(cfg_fluid["nu"]),
            V_inf=float(cfg_fluid["V_inf"]),
            alpha_deg=float(cfg_fluid["alpha_deg"]),
        )


@dataclass(frozen=True)
class FlowScales:
    """Conversion between SI and solver (network) units."""

    length: float  # [m]      solver length unit
    velocity: float  # [m/s]  solver velocity unit
    density: float  # [kg/m^3] solver density unit
    conditions: FlowConditions

    # ------------------------------------------------------------------ #
    # derived solver-unit parameters
    # ------------------------------------------------------------------ #
    @property
    def pressure(self) -> float:
        """Solver pressure unit [Pa]."""
        return self.density * self.velocity**2

    @property
    def nu_star(self) -> float:
        """Kinematic viscosity in solver units."""
        return self.conditions.nu / (self.velocity * self.length)

    @property
    def rho_star(self) -> float:
        return self.conditions.rho / self.density

    @property
    def inflow_star(self) -> Tuple[float, float, float]:
        u, v, w = self.conditions.velocity
        return (u / self.velocity, v / self.velocity, w / self.velocity)

    @property
    def is_nondimensional(self) -> bool:
        return not (
            math.isclose(self.length, 1.0)
            and math.isclose(self.velocity, 1.0)
            and math.isclose(self.density, 1.0)
        )

    # ------------------------------------------------------------------ #
    # conversions
    # ------------------------------------------------------------------ #
    def to_solver_length(self, x_m: np.ndarray | float) -> np.ndarray | float:
        return x_m / self.length

    def to_si_length(self, x_star: np.ndarray | float) -> np.ndarray | float:
        return x_star * self.length

    def to_si_velocity(self, u_star: np.ndarray) -> np.ndarray:
        return u_star * self.velocity

    def to_si_pressure(self, p_star: np.ndarray) -> np.ndarray:
        return p_star * self.pressure

    def to_si_velocity_gradient(self, g_star: np.ndarray) -> np.ndarray:
        return g_star * self.velocity / self.length

    def pressure_coefficient(self, p_star: np.ndarray, p_inf_star: float = 0.0) -> np.ndarray:
        """C_p = (p - p_inf) / (0.5 rho V_inf^2) computed from solver-unit pressure."""
        p_si = self.to_si_pressure(p_star - p_inf_star)
        return p_si / self.conditions.dynamic_pressure

    @classmethod
    def build(
        cls,
        conditions: FlowConditions,
        cfg_nondim: Mapping[str, Any],
        chord: float,
        span: float,
    ) -> "FlowScales":
        """Create the scales from the `custom.nondim` config block."""
        if not bool(cfg_nondim.get("enabled", True)):
            return cls(length=1.0, velocity=1.0, density=1.0, conditions=conditions)

        length_ref = cfg_nondim.get("length_ref", "chord")
        if isinstance(length_ref, str):
            key = length_ref.lower()
            if key == "chord":
                length = chord
            elif key == "span":
                length = span
            else:
                raise ValueError(f"Unknown nondim.length_ref '{length_ref}'")
        else:
            length = float(length_ref)

        return cls(
            length=length,
            velocity=conditions.V_inf,
            density=conditions.rho,
            conditions=conditions,
        )

    def summary(self, chord: float) -> str:
        c = self.conditions
        u, v, w = c.velocity
        return (
            f"Flow: V_inf={c.V_inf:.3f} m/s, alpha={c.alpha_deg:.2f} deg "
            f"-> (u, v, w) = ({u:.3f}, {v:.3f}, {w:.3f}) m/s | "
            f"rho={c.rho} kg/m^3, nu={c.nu:.3e} m^2/s | "
            f"Re_chord={c.reynolds(chord):.3e} | "
            f"scales: L={self.length:.4f} m, U={self.velocity:.3f} m/s, "
            f"p={self.pressure:.3f} Pa | nu*={self.nu_star:.3e}, rho*={self.rho_star:.3f}"
        )
