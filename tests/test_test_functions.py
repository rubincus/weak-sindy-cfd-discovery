"""Tests for the compact test-function families."""

from __future__ import annotations

import numpy as np
import pytest

from weak_sindy_robust.problems import Burgers1DSpec
from weak_sindy_robust.solvers import BurgersRK4Solver
from weak_sindy_robust.test_functions import (
    SeparableTestFunctionFamily,
    TensorProductTestFunctionConfig,
    kernel_derivative,
)

FAMILIES = [("compact_cosine", 4), ("poly_bump", 4), ("exp_bump", 4)]


@pytest.mark.parametrize("family,p", FAMILIES)
def test_kernel_derivatives_match_finite_differences(family: str, p: int) -> None:
    """Analytic first and second derivatives agree with central differences inside the support."""
    a = 0.9
    s = np.linspace(-0.85, 0.85, 341)
    h = 1.0e-5
    for order in (1, 2):
        exact = kernel_derivative(family, s, a, order, p=p)
        approx = (kernel_derivative(family, s + h, a, order - 1, p=p) - kernel_derivative(family, s - h, a, order - 1, p=p)) / (2 * h)
        assert np.max(np.abs(exact - approx)) < 1.0e-4 * max(1.0, np.max(np.abs(exact)))


@pytest.mark.parametrize("family,p", FAMILIES)
def test_kernel_and_first_derivative_vanish_outside_support(family: str, p: int) -> None:
    """The kernel and its first derivative vanish at and beyond |s| = a."""
    a = 0.9
    s = np.array([-1.2, -a, a, 1.2])
    assert np.allclose(kernel_derivative(family, s, a, 0, p=p), 0.0, atol=1.0e-12)
    assert np.allclose(kernel_derivative(family, s, a, 1, p=p), 0.0, atol=1.0e-12)


@pytest.mark.parametrize("family,p", FAMILIES)
def test_weak_second_derivative_identity(family: str, p: int) -> None:
    """Integration by parts on a finely sampled periodic field: int u_xx phi = int u phi_xx."""
    x = np.linspace(0.0, 2.0 * np.pi, 2048, endpoint=False)
    dx = x[1] - x[0]
    u = 0.9 * np.sin(x) + 0.35 * np.sin(2.0 * x + 0.3)
    uxx = -0.9 * np.sin(x) - 1.4 * np.sin(2.0 * x + 0.3)
    s = x - 2.0
    lhs = np.sum(uxx * kernel_derivative(family, s, 0.9, 0, p=p)) * dx
    rhs = np.sum(u * kernel_derivative(family, s, 0.9, 2, p=p)) * dx
    assert abs(lhs - rhs) < 1.0e-2 * abs(lhs)


def test_family_assembly_shapes() -> None:
    """Every family yields the 14 x 10 weak system for the base Burgers library."""
    from weak_sindy_robust.libraries import BurgersBaseLibrary
    from weak_sindy_robust.weak_assembly import assemble_weak_system

    spec = Burgers1DSpec()
    data = BurgersRK4Solver(spec).solve()
    for family, p in FAMILIES:
        cfg = TensorProductTestFunctionConfig(family=family, p=p)
        fam = SeparableTestFunctionFamily(spec.grid, cfg)
        assert len(fam.centers()[0]) == 14
        system = assemble_weak_system(data.U_clean, spec.grid, BurgersBaseLibrary(), cfg)
        assert system.A.shape == (140, 6)
        assert np.all(np.isfinite(system.A))
