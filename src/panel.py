"""Hess-Smith panel method (constant source per panel + uniform vortex, Kutta condition).

Inviscid, incompressible reference for 2D airfoil pressure distributions and lift.
Nodes are ordered clockwise: trailing edge -> lower surface -> leading edge ->
upper surface -> trailing edge (first and last node at the trailing edge).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PanelSolution:
    x_mid: np.ndarray  # control points (panel midpoints)
    y_mid: np.ndarray
    cp: np.ndarray
    upper: np.ndarray  # bool mask: control point on the upper surface
    cl: float


def solve_panels(x: np.ndarray, y: np.ndarray, alpha_rad: float) -> PanelSolution:
    """Solve for unit free stream at angle `alpha_rad`; coordinates in chord units."""
    n = len(x) - 1
    xm, ym = 0.5 * (x[:-1] + x[1:]), 0.5 * (y[:-1] + y[1:])
    dx, dy = np.diff(x), np.diff(y)
    length = np.hypot(dx, dy)
    theta = np.arctan2(dy, dx)

    # r[i, j] = distance from control point i to node j; beta[i, j] = angle subtended by panel j
    rx = xm[:, None] - x[None, :]
    ry = ym[:, None] - y[None, :]
    r = np.hypot(rx, ry)
    cross = rx[:, :-1] * ry[:, 1:] - ry[:, :-1] * rx[:, 1:]
    dot = rx[:, :-1] * rx[:, 1:] + ry[:, :-1] * ry[:, 1:]
    beta = np.arctan2(cross, dot)
    np.fill_diagonal(beta, np.pi)
    log_r = np.log(r[:, 1:] / r[:, :-1])
    np.fill_diagonal(log_r, 0.0)

    dth = theta[:, None] - theta[None, :]
    s, c = np.sin(dth), np.cos(dth)
    an = (s * log_r + c * beta) / (2 * np.pi)  # source -> normal velocity
    bn = (c * log_r - s * beta) / (2 * np.pi)  # vortex -> normal velocity
    at = (s * beta - c * log_r) / (2 * np.pi)  # source -> tangential velocity
    bt = (s * log_r + c * beta) / (2 * np.pi)  # vortex -> tangential velocity

    A = np.zeros((n + 1, n + 1))
    rhs = np.zeros(n + 1)
    A[:n, :n] = an
    A[:n, n] = bn.sum(axis=1)
    rhs[:n] = -np.sin(alpha_rad - theta)
    # Kutta: tangential velocities on the first and last panel cancel
    A[n, :n] = at[0] + at[-1]
    A[n, n] = bt[0].sum() + bt[-1].sum()
    rhs[n] = -np.cos(alpha_rad - theta[0]) - np.cos(alpha_rad - theta[-1])

    sol = np.linalg.solve(A, rhs)
    q, gamma = sol[:n], sol[n]
    vt = np.cos(alpha_rad - theta) + at @ q + gamma * bt.sum(axis=1)
    cp = 1.0 - vt**2
    chord = x.max() - x.min()
    cl = 2.0 * gamma * length.sum() / chord
    i_le = int(np.argmin(x))
    upper = np.arange(n) >= i_le
    return PanelSolution(x_mid=xm, y_mid=ym, cp=cp, upper=upper, cl=float(cl))


def naca4(code: str = "0012", n: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """Clockwise NACA 4-digit nodes (TE -> lower -> LE -> upper -> TE), closed TE."""
    m, p, t = int(code[0]) / 100, int(code[1]) / 10, int(code[2:]) / 100
    beta = np.linspace(0.0, np.pi, n)
    xc = 0.5 * (1.0 - np.cos(beta))
    yt = 5 * t * (0.2969 * np.sqrt(xc) - 0.1260 * xc - 0.3516 * xc**2 + 0.2843 * xc**3 - 0.1036 * xc**4)
    if m > 0:
        yc = np.where(xc < p, m / p**2 * (2 * p * xc - xc**2), m / (1 - p) ** 2 * (1 - 2 * p + 2 * p * xc - xc**2))
        dyc = np.where(xc < p, 2 * m / p**2 * (p - xc), 2 * m / (1 - p) ** 2 * (p - xc))
    else:
        yc = dyc = np.zeros_like(xc)
    th = np.arctan(dyc)
    xu, yu = xc - yt * np.sin(th), yc + yt * np.cos(th)
    xl, yl = xc + yt * np.sin(th), yc - yt * np.cos(th)
    x = np.concatenate([xl[::-1], xu[1:]])
    y = np.concatenate([yl[::-1], yu[1:]])
    return x, y
