"""Geometry pipeline: STL (or procedural fallback) -> Modulus-Sym geometries.

Pipeline
--------
1. `load_wing_mesh`   - read the STL with trimesh, convert CAD units to metres,
                        remap the CAD axes to the solver frame
                        (x streamwise, y spanwise, z up) and centre the span.
                        Falls back to a procedurally extruded airfoil when the
                        STL is missing.
2. `measure_wing`     - chord, span and planform reference area.
3. `build_domain`     - scale to solver units, wrap the mesh in a
                        `Tessellation`, create the virtual wind tunnel `Box`
                        and the fluid CSG volume `tunnel - wing`, together
                        with the sympy criteria that select the tunnel faces.

Swapping the baseline wing for the BWB only requires a different
`custom.geometry.stl_path` (plus `units_scale` / `axis_map` if the CAD frame
differs).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import sympy as sp
import trimesh
from stl import mesh as np_mesh

from modulus.sym.geometry import Geometry
from modulus.sym.geometry.primitives_3d import Box
from modulus.sym.geometry.tessellation import Tessellation

from src.physics import FlowScales

logger = logging.getLogger(__name__)

_AXES = {"x": 0, "y": 1, "z": 2}


# --------------------------------------------------------------------------- #
# Data containers
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class BoxBounds:
    """Axis-aligned bounds (solver units)."""

    x_min: float
    x_max: float
    y_min: float
    y_max: float
    z_min: float
    z_max: float

    @property
    def lower(self) -> Tuple[float, float, float]:
        return (self.x_min, self.y_min, self.z_min)

    @property
    def upper(self) -> Tuple[float, float, float]:
        return (self.x_max, self.y_max, self.z_max)

    @property
    def center(self) -> Tuple[float, float, float]:
        return tuple(0.5 * (a + b) for a, b in zip(self.lower, self.upper))  # type: ignore[return-value]

    @property
    def half_extent(self) -> Tuple[float, float, float]:
        return tuple(0.5 * (b - a) for a, b in zip(self.lower, self.upper))  # type: ignore[return-value]

    @property
    def max_extent(self) -> float:
        return float(max(b - a for a, b in zip(self.lower, self.upper)))

    def as_sympy_bounds(self) -> Dict[sp.Symbol, Tuple[float, float]]:
        x, y, z = sp.symbols("x y z")
        return {
            x: (self.x_min, self.x_max),
            y: (self.y_min, self.y_max),
            z: (self.z_min, self.z_max),
        }

    @classmethod
    def from_array(cls, bounds: np.ndarray) -> "BoxBounds":
        lo, hi = np.asarray(bounds, dtype=float)
        return cls(lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])


@dataclass(frozen=True)
class WingDimensions:
    """Reference dimensions of the body in SI units."""

    chord: float  # streamwise extent [m]
    span: float  # full span [m]
    ref_area: float  # planform area of the *full* body [m^2]
    bounds_si: BoxBounds


@dataclass(frozen=True)
class BoundaryCriteria:
    """Sympy criteria selecting the tunnel faces of the fluid CSG geometry."""

    inlet: sp.Basic
    outlet: sp.Basic
    walls: sp.Basic
    symmetry: Optional[sp.Basic]
    wing: Optional[sp.Basic]


@dataclass
class WingGeometry:
    """Everything the constraints need, expressed in solver units."""

    mesh: trimesh.Trimesh  # body surface (solver units)
    wing: Geometry  # Modulus Tessellation of the body
    tunnel: Box  # virtual wind tunnel
    fluid: Geometry  # tunnel - wing
    tunnel_bounds: BoxBounds
    wing_bounds: BoxBounds
    near_field_bounds: Optional[BoxBounds]
    criteria: BoundaryCriteria
    dims: WingDimensions
    length_scale: float  # metres per solver length unit
    half_model: bool
    source: str  # "stl" | "procedural"

    @property
    def ref_area_star(self) -> float:
        """Planform area of the *modelled* part of the body in solver units."""
        scale = 0.5 if self.half_model else 1.0
        return scale * self.dims.ref_area / self.length_scale**2


# --------------------------------------------------------------------------- #
# Mesh loading / pre-processing
# --------------------------------------------------------------------------- #
def _axis_map_matrix(axis_map: Sequence[str]) -> np.ndarray:
    """Build a 3x3 matrix M such that  x_solver = M @ x_cad."""
    if len(axis_map) != 3:
        raise ValueError("axis_map must have exactly three entries")
    M = np.zeros((3, 3), dtype=float)
    used = set()
    for i, token in enumerate(axis_map):
        token = token.strip().lower()
        sign = -1.0 if token.startswith("-") else 1.0
        axis = token.lstrip("+-")
        if axis not in _AXES or axis in used:
            raise ValueError(f"Invalid axis_map entry '{token}'")
        used.add(axis)
        M[i, _AXES[axis]] = sign
    return M


def _ensure_outward_normals(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Make the surface normals point out of the solid (positive volume)."""
    if not mesh.is_winding_consistent:
        trimesh.repair.fix_winding(mesh)
    if mesh.is_watertight and mesh.volume < 0:
        mesh.invert()
    elif not mesh.is_watertight:
        trimesh.repair.fix_normals(mesh)
    return mesh


def procedural_wing_mesh(
    chord: float,
    span: float,
    max_camber: float = 0.02,
    camber_position: float = 0.4,
    thickness: float = 0.075,
    n_chord: int = 120,
    n_span: int = 60,
) -> trimesh.Trimesh:
    """Procedural straight wing extruded from a NACA 4-digit-like section.

    Used only when the STL cannot be found. The section is closed at the
    trailing edge and the wing is capped at both tips, so the mesh is
    watertight. Output frame: x chord (LE at 0), y span (centred), z up.
    """
    m, p, t = max_camber, camber_position, thickness
    beta = np.linspace(0.0, np.pi, n_chord)
    xc = 0.5 * (1.0 - np.cos(beta))  # cosine spacing, LE -> TE

    # thickness distribution (closed trailing edge)
    yt = 5.0 * t * (
        0.2969 * np.sqrt(xc) - 0.1260 * xc - 0.3516 * xc**2 + 0.2843 * xc**3 - 0.1036 * xc**4
    )
    # camber line
    yc = np.where(
        xc < p,
        m / max(p**2, 1e-12) * (2.0 * p * xc - xc**2),
        m / max((1.0 - p) ** 2, 1e-12) * ((1.0 - 2.0 * p) + 2.0 * p * xc - xc**2),
    )
    dyc = np.where(
        xc < p,
        2.0 * m / max(p**2, 1e-12) * (p - xc),
        2.0 * m / max((1.0 - p) ** 2, 1e-12) * (p - xc),
    )
    theta = np.arctan(dyc)
    xu, zu = xc - yt * np.sin(theta), yc + yt * np.cos(theta)
    xl, zl = xc + yt * np.sin(theta), yc - yt * np.cos(theta)

    # closed section polygon: TE -> upper -> LE -> lower -> TE (counter-clockwise in x-z)
    sec_x = np.concatenate([xu[::-1], xl[1:-1]]) * chord
    sec_z = np.concatenate([zu[::-1], zl[1:-1]]) * chord
    n_sec = sec_x.size

    y_stations = np.linspace(-0.5 * span, 0.5 * span, n_span + 1)
    vertices = np.array(
        [[x, y, z] for y in y_stations for x, z in zip(sec_x, sec_z)], dtype=float
    )

    faces: List[List[int]] = []
    for j in range(n_span):
        base0, base1 = j * n_sec, (j + 1) * n_sec
        for i in range(n_sec):
            i1 = (i + 1) % n_sec
            faces.append([base0 + i, base0 + i1, base1 + i])
            faces.append([base0 + i1, base1 + i1, base1 + i])

    # tip caps: strip triangulation between the upper and lower curves
    n_up = n_chord  # indices 0..n_chord-1 are the upper surface (TE -> LE)
    def cap(base: int, flip: bool) -> None:
        upper = [base + k for k in range(n_up)]  # TE -> LE
        lower = [base + 0] + [base + n_sec - k for k in range(1, n_chord - 1)] + [base + n_up - 1]
        for k in range(n_chord - 1):
            tri_a = [upper[k], lower[k], upper[k + 1]]
            tri_b = [lower[k], lower[k + 1], upper[k + 1]]
            for tri in (tri_a, tri_b):
                if len(set(tri)) == 3:
                    faces.append(tri[::-1] if flip else tri)

    cap(0, flip=False)
    cap(n_span * n_sec, flip=True)

    mesh = trimesh.Trimesh(vertices=vertices, faces=np.asarray(faces), process=True)
    mesh.merge_vertices()
    trimesh.repair.fix_normals(mesh)
    return _ensure_outward_normals(mesh)


def load_wing_mesh(
    cfg_geom: Mapping[str, Any], stl_path: Path
) -> Tuple[trimesh.Trimesh, str]:
    """Load the body surface in SI units, expressed in the solver frame."""
    if stl_path.is_file():
        mesh = trimesh.load_mesh(str(stl_path), force="mesh")
        if not isinstance(mesh, trimesh.Trimesh) or mesh.faces.shape[0] == 0:
            raise RuntimeError(f"STL '{stl_path}' did not yield a triangle mesh")
        source = "stl"
        logger.info(
            "Loaded STL '%s': %d triangles, bounds (CAD units) %s",
            stl_path,
            mesh.faces.shape[0],
            np.round(mesh.bounds, 3).tolist(),
        )
        # units + axis remap (handles reflections: trimesh fixes winding)
        M = _axis_map_matrix(cfg_geom.get("axis_map", ["x", "y", "z"]))
        T = np.eye(4)
        T[:3, :3] = float(cfg_geom.get("units_scale", 1.0)) * M
        mesh.apply_transform(T)
    else:
        fb = cfg_geom.get("fallback", {})
        logger.warning(
            "STL '%s' not found - using procedural fallback wing (chord=%.4f m, span=%.3f m)",
            stl_path,
            float(fb.get("chord", 0.25)),
            float(fb.get("span", 1.2)),
        )
        mesh = procedural_wing_mesh(
            chord=float(fb.get("chord", 0.25)),
            span=float(fb.get("span", 1.2)),
            max_camber=float(fb.get("max_camber", 0.02)),
            camber_position=float(fb.get("camber_position", 0.4)),
            thickness=float(fb.get("thickness", 0.075)),
            n_chord=int(fb.get("n_chord", 120)),
            n_span=int(fb.get("n_span", 60)),
        )
        source = "procedural"

    # translate into the canonical pose
    lo, hi = mesh.bounds
    shift = np.zeros(3)
    if bool(cfg_geom.get("center_span", True)):
        shift[1] = -0.5 * (lo[1] + hi[1])
    if bool(cfg_geom.get("leading_edge_at_origin", True)):
        shift[0] = -lo[0]
        shift[2] = -0.5 * (lo[2] + hi[2])
    mesh.apply_translation(shift)
    mesh = _ensure_outward_normals(mesh)

    logger.info(
        "Body in solver frame [m]: bounds %s, watertight=%s, volume=%.4e m^3",
        np.round(mesh.bounds, 4).tolist(),
        mesh.is_watertight,
        mesh.volume,
    )
    return mesh, source


def measure_wing(mesh: trimesh.Trimesh) -> WingDimensions:
    """Reference dimensions from the mesh (SI units, solver frame)."""
    bounds = BoxBounds.from_array(mesh.bounds)
    chord = bounds.x_max - bounds.x_min
    span = bounds.y_max - bounds.y_min
    # planform area: each z-projected facet is counted twice (upper + lower)
    ref_area = 0.5 * float(np.sum(mesh.area_faces * np.abs(mesh.face_normals[:, 2])))
    return WingDimensions(chord=chord, span=span, ref_area=ref_area, bounds_si=bounds)


# --------------------------------------------------------------------------- #
# Modulus geometries
# --------------------------------------------------------------------------- #
def trimesh_to_tessellation(mesh: trimesh.Trimesh, airtight: bool = True) -> Tessellation:
    """Wrap a trimesh surface in a Modulus-Sym `Tessellation`."""
    data = np.zeros(mesh.faces.shape[0], dtype=np_mesh.Mesh.dtype)
    stl_mesh = np_mesh.Mesh(data, remove_empty_areas=False)
    stl_mesh.vectors[:] = np.asarray(mesh.triangles, dtype=np.float32)
    stl_mesh.update_normals()
    return Tessellation(stl_mesh, airtight=airtight)


def _tunnel_bounds(
    wing: BoxBounds, chord_star: float, cfg_tunnel: Mapping[str, Any], half_model: bool
) -> BoxBounds:
    up = float(cfg_tunnel["upstream"]) * chord_star
    down = float(cfg_tunnel["downstream"]) * chord_star
    lat = float(cfg_tunnel["lateral"]) * chord_star
    vert = float(cfg_tunnel["vertical"]) * chord_star
    z_mid = 0.5 * (wing.z_min + wing.z_max)
    y_min = 0.0 if half_model else wing.y_min - lat
    return BoxBounds(
        x_min=wing.x_min - up,
        x_max=wing.x_max + down,
        y_min=y_min,
        y_max=wing.y_max + lat,
        z_min=z_mid - vert,
        z_max=z_mid + vert,
    )


def _near_field_bounds(
    wing: BoxBounds,
    tunnel: BoxBounds,
    chord_star: float,
    cfg_near: Mapping[str, Any],
    half_model: bool,
) -> BoxBounds:
    up = float(cfg_near["upstream"]) * chord_star
    down = float(cfg_near["downstream"]) * chord_star
    lat = float(cfg_near["lateral"]) * chord_star
    vert = float(cfg_near["vertical"]) * chord_star
    z_mid = 0.5 * (wing.z_min + wing.z_max)
    y_min = tunnel.y_min if half_model else max(tunnel.y_min, wing.y_min - lat)
    return BoxBounds(
        x_min=max(tunnel.x_min, wing.x_min - up),
        x_max=min(tunnel.x_max, wing.x_max + down),
        y_min=y_min,
        y_max=min(tunnel.y_max, wing.y_max + lat),
        z_min=max(tunnel.z_min, z_mid - vert),
        z_max=min(tunnel.z_max, z_mid + vert),
    )


def _face_criteria(tunnel: BoxBounds, half_model: bool) -> BoundaryCriteria:
    """Face selectors combining position *and* outward normal.

    The normal test makes the selection unambiguous at the box edges (a point
    on the symmetry plane lying within `tol` of z_max must not count as a
    wall point) and keeps the body surface - also part of the CSG boundary -
    out of the tunnel-face constraints.
    """
    x, y, z = sp.symbols("x y z")
    nx, ny, nz = sp.symbols("normal_x normal_y normal_z")
    tol = 1.0e-5 * tunnel.max_extent
    on_x_min = sp.And(sp.Abs(x - tunnel.x_min) < tol, nx < -0.5)
    on_x_max = sp.And(sp.Abs(x - tunnel.x_max) < tol, nx > 0.5)
    on_y_min = sp.And(sp.Abs(y - tunnel.y_min) < tol, ny < -0.5)
    on_y_max = sp.And(sp.Abs(y - tunnel.y_max) < tol, ny > 0.5)
    on_z_min = sp.And(sp.Abs(z - tunnel.z_min) < tol, nz < -0.5)
    on_z_max = sp.And(sp.Abs(z - tunnel.z_max) < tol, nz > 0.5)

    wall_faces = [on_z_min, on_z_max, on_y_max]
    if not half_model:
        wall_faces.append(on_y_min)

    return BoundaryCriteria(
        inlet=on_x_min,
        outlet=on_x_max,
        walls=sp.Or(*wall_faces),
        symmetry=on_y_min if half_model else None,
        wing=(y >= 0.0) if half_model else None,
    )


def build_domain(
    mesh_si: trimesh.Trimesh,
    dims: WingDimensions,
    scales: FlowScales,
    cfg_geom: Mapping[str, Any],
    cfg_tunnel: Mapping[str, Any],
    cfg_near_field: Optional[Mapping[str, Any]] = None,
    source: str = "stl",
) -> WingGeometry:
    """Create the Modulus geometries in solver units."""
    half_model = bool(cfg_geom.get("half_model", True))

    mesh = mesh_si.copy()
    mesh.apply_scale(1.0 / scales.length)
    wing_bounds = BoxBounds.from_array(mesh.bounds)
    chord_star = float(scales.to_solver_length(dims.chord))

    wing_geo = trimesh_to_tessellation(mesh, airtight=bool(cfg_geom.get("airtight", True)))
    tunnel_bounds = _tunnel_bounds(wing_bounds, chord_star, cfg_tunnel, half_model)
    tunnel = Box(tunnel_bounds.lower, tunnel_bounds.upper)
    fluid = tunnel - wing_geo

    near_bounds = None
    if cfg_near_field is not None and bool(cfg_near_field.get("enabled", False)):
        mode = str(cfg_near_field.get("mode", "box")).lower()
        # AABB only for legacy box sampling / monitors; sdf mode needs no hard box.
        if mode == "box":
            near_bounds = _near_field_bounds(
                wing_bounds, tunnel_bounds, chord_star, cfg_near_field, half_model
            )
        elif mode != "sdf":
            logger.warning("Unknown near_field.mode '%s' - expected 'box' or 'sdf'", mode)

    criteria = _face_criteria(tunnel_bounds, half_model)

    logger.info(
        "Tunnel (solver units): x[%.3f, %.3f] y[%.3f, %.3f] z[%.3f, %.3f] | half_model=%s",
        tunnel_bounds.x_min,
        tunnel_bounds.x_max,
        tunnel_bounds.y_min,
        tunnel_bounds.y_max,
        tunnel_bounds.z_min,
        tunnel_bounds.z_max,
        half_model,
    )

    return WingGeometry(
        mesh=mesh,
        wing=wing_geo,
        tunnel=tunnel,
        fluid=fluid,
        tunnel_bounds=tunnel_bounds,
        wing_bounds=wing_bounds,
        near_field_bounds=near_bounds,
        criteria=criteria,
        dims=dims,
        length_scale=scales.length,
        half_model=half_model,
        source=source,
    )
