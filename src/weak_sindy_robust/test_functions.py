"""Weak-form test functions.

All one-dimensional kernels are supported on [-a, a] and are combined as tensor
products in space and time, psi_m(x, t) = phi_ax(x - x_m) * phi_at(t - t_m).

- ``compact_cosine``: raised cosine 0.5 * (1 + cos(pi s / a)). The kernel and its
  first derivative vanish at s = +-a, and the second derivative is bounded. This
  is the family used in the main experiments of the article.
- ``poly_bump``: piecewise polynomial (1 - (s / a)^2)^p. Derivatives up to order
  p - 1 vanish at s = +-a.
- ``exp_bump``: infinitely differentiable bump exp(1 - 1 / (1 - (s / a)^2)),
  normalised to one at s = 0. Derivatives up to second order are implemented,
  which covers the base Burgers library.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.polynomial import Polynomial

from weak_sindy_robust.grids import Grid1D

FAMILIES = ("compact_cosine", "poly_bump", "exp_bump")


def compact_cosine(s: np.ndarray, a: float) -> np.ndarray:
    """Evaluate the compact cosine kernel."""
    out = np.zeros_like(s, dtype=float)
    mask = np.abs(s) <= a
    out[mask] = 0.5 * (1.0 + np.cos(np.pi * s[mask] / a))
    return out


def compact_cosine_d1(s: np.ndarray, a: float) -> np.ndarray:
    """Evaluate the first derivative of the compact cosine kernel."""
    out = np.zeros_like(s, dtype=float)
    mask = np.abs(s) <= a
    out[mask] = -0.5 * np.pi / a * np.sin(np.pi * s[mask] / a)
    return out


def compact_cosine_d2(s: np.ndarray, a: float) -> np.ndarray:
    """Evaluate the second derivative of the compact cosine kernel."""
    out = np.zeros_like(s, dtype=float)
    mask = np.abs(s) <= a
    out[mask] = -0.5 * (np.pi / a) ** 2 * np.cos(np.pi * s[mask] / a)
    return out


def compact_cosine_d3(s: np.ndarray, a: float) -> np.ndarray:
    """Evaluate the third derivative of the compact cosine kernel."""
    out = np.zeros_like(s, dtype=float)
    mask = np.abs(s) <= a
    out[mask] = 0.5 * (np.pi / a) ** 3 * np.sin(np.pi * s[mask] / a)
    return out


def compact_cosine_d4(s: np.ndarray, a: float) -> np.ndarray:
    """Evaluate the fourth derivative of the compact cosine kernel."""
    out = np.zeros_like(s, dtype=float)
    mask = np.abs(s) <= a
    out[mask] = 0.5 * (np.pi / a) ** 4 * np.cos(np.pi * s[mask] / a)
    return out


_COSINE = (compact_cosine, compact_cosine_d1, compact_cosine_d2, compact_cosine_d3, compact_cosine_d4)


def poly_bump(s: np.ndarray, a: float, p: int = 4, order: int = 0) -> np.ndarray:
    """Evaluate the order-th derivative of (1 - (s/a)^2)^p on [-a, a]."""
    poly = Polynomial([1.0, 0.0, -1.0 / a**2]) ** int(p)
    if order:
        poly = poly.deriv(order)
    out = np.zeros_like(s, dtype=float)
    mask = np.abs(s) <= a
    out[mask] = poly(s[mask])
    return out


def exp_bump(s: np.ndarray, a: float, order: int = 0) -> np.ndarray:
    """Evaluate the order-th derivative (order <= 2) of exp(1 - 1/(1 - (s/a)^2))."""
    if order > 2:
        raise NotImplementedError("exp_bump derivatives are implemented up to second order.")
    out = np.zeros_like(s, dtype=float)
    mask = np.abs(s) < a
    sm = s[mask]
    q = 1.0 - (sm / a) ** 2
    phi = np.exp(1.0 - 1.0 / q)
    if order == 0:
        out[mask] = phi
        return out
    h = -2.0 * sm / (a**2 * q**2)
    if order == 1:
        out[mask] = phi * h
        return out
    dh = -2.0 / (a**2 * q**2) - 8.0 * sm**2 / (a**4 * q**3)
    out[mask] = phi * (h**2 + dh)
    return out


def kernel_derivative(family: str, s: np.ndarray, a: float, order: int, p: int = 4) -> np.ndarray:
    """Evaluate the order-th derivative of a one-dimensional kernel."""
    if family == "compact_cosine":
        return _COSINE[order](s, a)
    if family == "poly_bump":
        return poly_bump(s, a, p=p, order=order)
    if family == "exp_bump":
        return exp_bump(s, a, order=order)
    raise ValueError(f"Unknown test-function family: {family}")


@dataclass(frozen=True)
class TensorProductTestFunctionConfig:
    """Configuration for tensor-product compact test functions."""

    ax: float = 0.90
    ay: float | None = None
    at: float = 0.22
    nxc: int = 14
    nyc: int | None = None
    ntc: int = 10
    family: str = "compact_cosine"
    center_policy: str = "interior_uniform"
    p: int = 4


class SeparableTestFunctionFamily:
    """Tensor-product compact test functions psi(x, t) = phi(x - x_m) phi(t - t_m)."""

    def __init__(self, grid: Grid1D, cfg: TensorProductTestFunctionConfig):
        """Create the family on a grid."""
        if cfg.family not in FAMILIES:
            raise ValueError(f"Unknown test-function family: {cfg.family}")
        if cfg.center_policy != "interior_uniform":
            raise ValueError("Only interior_uniform centers are implemented.")
        self.grid = grid
        self.cfg = cfg

    def centers(self) -> tuple[np.ndarray, np.ndarray]:
        """Return uniform centers whose supports lie inside [0, L] x [0, T]."""
        xc = np.linspace(self.cfg.ax, self.grid.L - self.cfg.ax, self.cfg.nxc)
        tc = np.linspace(self.cfg.at, self.grid.T - self.cfg.at, self.cfg.ntc)
        return xc, tc

    def _phi(self, s: np.ndarray, a: float, order: int) -> np.ndarray:
        return kernel_derivative(self.cfg.family, s, a, order, p=self.cfg.p)

    def evaluate_all_for_center(self, xm: float, tm: float) -> dict[str, np.ndarray]:
        """Evaluate psi and the derivatives used by the weak libraries for one center."""
        Xg, Tg = np.meshgrid(self.grid.x, self.grid.t)
        sx = Xg - xm
        st = Tg - tm
        ax, at = self.cfg.ax, self.cfg.at

        px = self._phi(sx, ax, 0)
        pt = self._phi(st, at, 0)
        evals = {
            "psi": px * pt,
            "psi_t": px * self._phi(st, at, 1),
            "psi_x": self._phi(sx, ax, 1) * pt,
            "psi_xx": self._phi(sx, ax, 2) * pt,
        }
        if self.cfg.family != "exp_bump":
            evals["psi_xxx"] = self._phi(sx, ax, 3) * pt
            evals["psi_xxxx"] = self._phi(sx, ax, 4) * pt
        return evals


# Backwards-compatible name used by earlier scripts.
CompactCosineTestFunctionFamily = SeparableTestFunctionFamily


def test_function_config_from_method(method_cfg: dict) -> TensorProductTestFunctionConfig:
    """Build a weak test-function config from a method dictionary."""
    cfg = method_cfg.get("test_functions", {})
    return TensorProductTestFunctionConfig(
        ax=float(cfg.get("ax", 0.90)),
        ay=float(cfg["ay"]) if cfg.get("ay") is not None else None,
        at=float(cfg.get("at", 0.22)),
        nxc=int(cfg.get("nxc", 14)),
        nyc=int(cfg["nyc"]) if cfg.get("nyc") is not None else None,
        ntc=int(cfg.get("ntc", 10)),
        family=cfg.get("family", "compact_cosine"),
        center_policy=cfg.get("center_policy", "interior_uniform"),
        p=int(cfg.get("p", 4)),
    )
