"""Regenerate every figure of the article from the stored experiment results.

Run the experiment configurations first (see README), then:

    python scripts/make_paper_figures.py --results results --out results/paper_figures

Each figure is written as a vector PDF whose width equals the 5-inch text width
of the journal template (3.1 inches for the POD portrait), so that it is printed
at its natural size: Computer Modern, the typeface of the text, at 9 pt for axis
labels and titles, 8 pt for tick labels and legends, and 7.5 pt or more for
annotations.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from weak_sindy_robust.config import load_config  # noqa: E402
from weak_sindy_robust.libraries import library_from_config  # noqa: E402
from weak_sindy_robust.noise import noise_model_from_config  # noqa: E402
from weak_sindy_robust.problems import burgers_spec_from_config  # noqa: E402
from weak_sindy_robust.regressors import fit_regressor  # noqa: E402
from weak_sindy_robust.strong_assembly import assemble_strong_system  # noqa: E402
from weak_sindy_robust.test_functions import (  # noqa: E402
    TensorProductTestFunctionConfig,
    kernel_derivative,
)
from weak_sindy_robust.weak_assembly import assemble_weak_system  # noqa: E402

WIDTH = 5.0  # inches, text width of the journal template
C_STRONG = "#D55E00"
C_WEAK = "#0072B2"
C_TRUE = "#4D4D4D"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_ORANGE = "#E69F00"
TERMS = [r"$1$", r"$u$", r"$u^2$", r"$u_x$", r"$uu_x$", r"$u_{xx}$"]
XI_STAR = np.array([0.0, 0.0, 0.0, 0.0, -1.0, 0.075])
# Noise levels of the single-realization sweep; "0" instead of "0.00" keeps the
# first two tick labels apart.
SWEEP_TICKS = ([0, 0.01, 0.03, 0.05, 0.08], [r"$0$", r"$0.01$", r"$0.03$", r"$0.05$", r"$0.08$"])

plt.rcParams.update(
    {
        # Computer Modern, the typeface of the manuscript text, for text and
        # mathematics alike; tick labels go through mathtext so that the
        # minus sign is typeset correctly.
        "font.family": "serif",
        "font.serif": ["cmr10"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.linewidth": 0.6,
        "lines.linewidth": 1.2,
        "lines.markersize": 4,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "axes.grid": True,
        "grid.linewidth": 0.4,
        "grid.alpha": 0.35,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 600,
        "figure.dpi": 150,
    }
)


def panel(ax, label: str, x: float = -0.16, y: float = 1.03) -> None:
    """Write a panel label."""
    ax.text(x, y, label, transform=ax.transAxes, fontsize=9.5, va="bottom", ha="left")


def save(fig, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=200)
    plt.close(fig)


def metrics(R: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(R / name / "metrics.csv")


def coefficients(R: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(R / name / "coefficients.csv")


def as_bool(series: pd.Series) -> pd.Series:
    return series.astype(str).str.lower().eq("true")


def burgers_setup():
    cfg = load_config(ROOT / "configs" / "burgers_noise_sweep.yaml")
    spec = burgers_spec_from_config(cfg)
    lib = library_from_config(cfg)
    methods = {m["name"]: m for m in cfg["identification"]["methods"]}
    return cfg, spec, lib, methods


def noisy_field(R: Path, sigma: float, seed: int = 777) -> np.ndarray:
    path = R / "burgers_noise_sweep" / "noisy_cases" / f"noise_gaussian_iid_sigma_{sigma}_seed_{seed}.npz"
    return np.load(path, allow_pickle=True)["U_noisy"]


def rollout(R: Path, exp: str, method: str, sigma: float, seed: int = 777):
    path = R / exp / "rollouts" / f"rollout_{method}_gaussian_iid_sigma_{sigma}_seed_{seed}.npz"
    d = np.load(path, allow_pickle=True)
    ref = d["U_reference"] if "U_reference" in d.files else None
    return d["U_model"], ref, d["x"], d["t"]


# ----------------------------------------------------------------------------- Fig. 1
def fig01_fields(R: Path, out: Path) -> None:
    clean = np.load(R / "burgers_noise_sweep" / "clean_solution.npz", allow_pickle=True)
    x, t, U = clean["x"], clean["t"], clean["U_clean"]
    U5 = noisy_field(R, 0.05)
    U50 = noise_model_from_config({"type": "gaussian_iid", "sigma": 0.5}).apply(U, np.random.default_rng(777))
    vmax = float(np.max(np.abs(U)))
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 1.85), sharey=True, constrained_layout=True)
    titles = [r"clean, $\sigma=0$", r"$\sigma=0.05$", r"$\sigma=0.50$"]
    for k, (ax, F, title) in enumerate(zip(axes, [U, U5, U50], titles)):
        im = ax.pcolormesh(x, t, F, cmap="RdBu_r", vmin=-vmax, vmax=vmax, shading="auto", rasterized=True)
        ax.set_title(title, pad=3)
        ax.set_xlabel(r"$x$")
        ax.set_xticks([0, np.pi, 2 * np.pi], ["0", r"$\pi$", r"$2\pi$"])
        ax.grid(False)
        panel(ax, f"({'abc'[k]})", x=-0.08 if k else -0.30)
    axes[0].set_ylabel(r"$t$")
    cb = fig.colorbar(im, ax=axes, shrink=0.95, pad=0.02, extend="both")
    cb.set_label(r"$u^{\delta}(x,t)$")
    save(fig, out, "fig01_burgers_fields")


# ----------------------------------------------------------------------------- Fig. 2
def fig02_test_functions(out: Path) -> None:
    ax_, at_ = 0.90, 0.22
    s = np.linspace(-1.35 * ax_, 1.35 * ax_, 1601)
    # The three kernels are defined in the text; the legend names them only.
    fams = [("compact_cosine", "raised cosine", C_WEAK, "-"),
            ("poly_bump", "polynomial", C_GREEN, "--"),
            ("exp_bump", r"$C^\infty$ bump", C_PURPLE, ":")]
    fig = plt.figure(figsize=(WIDTH, 3.55), layout="constrained")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.15])
    a0 = fig.add_subplot(gs[0, 0])
    a1 = fig.add_subplot(gs[0, 1])
    a2 = fig.add_subplot(gs[1, :])
    for fam, lab, col, ls in fams:
        a0.plot(s / ax_, kernel_derivative(fam, s, ax_, 0, p=4), color=col, ls=ls, label=lab)
        d2 = kernel_derivative(fam, s, ax_, 2, p=4)
        a1.plot(s / ax_, d2 / np.max(np.abs(d2)), color=col, ls=ls)
    for a in (a0, a1):
        a.axvspan(-1, 1, color="0.85", alpha=0.5, lw=0, zorder=0)
        a.axvline(-1, color="0.3", lw=0.7, ls="-.")
        a.axvline(1, color="0.3", lw=0.7, ls="-.")
        a.set_xlabel(r"$s/a$")
        a.set_xlim(-1.35, 1.35)
    a0.set_ylabel(r"$\phi_a(s)$")
    # The support is marked below the zero line, where no curve is drawn.
    a0.set_ylim(-0.40, 1.10)
    a0.set_yticks([0, 0.5, 1])
    a0.annotate("", xy=(-1, -0.28), xytext=(1, -0.28),
                arrowprops=dict(arrowstyle="<->", lw=0.6, color="0.2", shrinkA=0, shrinkB=0))
    a0.text(0.0, -0.13, r"$\mathrm{supp}\,\phi_a=[-a,a]$", ha="center", va="center", fontsize=8)
    fig.legend(loc="outside upper center", ncol=3, handlelength=2.4, columnspacing=2.0)
    a1.set_ylabel(r"normalized $\phi_a''(s)$")
    panel(a0, "(a)")
    panel(a1, "(b)")

    # (c) space-time supports of the 14 x 10 test functions
    L, T = 2 * np.pi, 1.2
    xc = np.linspace(ax_, L - ax_, 14)
    tc = np.linspace(at_, T - at_, 10)
    Xc, Tc = np.meshgrid(xc, tc)
    xg = np.linspace(0, L, 400)
    tg = np.linspace(0, T, 200)
    m_x, m_t = 4, 3
    psi = np.outer(kernel_derivative("compact_cosine", tg - tc[m_t], at_, 0),
                   kernel_derivative("compact_cosine", xg - xc[m_x], ax_, 0))
    a2.contourf(xg, tg, np.where(psi > 1e-3, psi, np.nan), levels=8, cmap="Blues", alpha=0.85)
    for (i, j), col in [((m_x, m_t), C_WEAK), ((m_x + 1, m_t), "0.45"), ((m_x, m_t + 1), "0.45")]:
        a2.add_patch(Rectangle((xc[i] - ax_, tc[j] - at_), 2 * ax_, 2 * at_, fill=False, ec=col,
                               lw=1.1 if col == C_WEAK else 0.7, ls="-" if col == C_WEAK else "--"))
    a2.plot(Xc.ravel(), Tc.ravel(), "o", ms=2.2, color="0.25", zorder=3)
    a2.plot(xc[m_x], tc[m_t], "o", ms=3.5, color=C_WEAK, zorder=4)
    a2.annotate(r"$\mathrm{supp}\,\psi_m=[x_m-a_x,\,x_m+a_x]\times[t_m-a_t,\,t_m+a_t]$",
                xy=(xc[m_x] + ax_, tc[m_t] + at_), xytext=(xc[m_x] - 0.25, 1.085), fontsize=8, va="center",
                arrowprops=dict(arrowstyle="-", lw=0.6, color="0.2"))
    a2.set_xlim(0, L)
    a2.set_ylim(0, T)
    a2.set_xticks([0, np.pi / 2, np.pi, 3 * np.pi / 2, 2 * np.pi], ["0", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"])
    a2.set_xlabel(r"$x$")
    a2.set_ylabel(r"$t$")
    a2.grid(False)
    panel(a2, "(c)", x=-0.075)
    save(fig, out, "fig02_test_functions")


# ----------------------------------------------------------------------------- Fig. 3
def fig03_coefficients_support(R: Path, out: Path) -> None:
    c = coefficients(R, "burgers_noise_sweep")
    cols = ["coef_1", "coef_u", "coef_u2", "coef_ux", "coef_uux", "coef_uxx"]
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(WIDTH, 2.3), layout="constrained",
                                 gridspec_kw={"width_ratios": [1.1, 1.0]})
    sel = c[np.isclose(c.sigma, 0.05)]
    strong = sel[sel.method == "strong_stlsq"][cols].values[0]
    weak = sel[sel.method == "weak_stlsq"][cols].values[0]
    pos = np.arange(6)
    w = 0.26
    a0.bar(pos - w, XI_STAR, w, color=C_TRUE, label="reference")
    a0.bar(pos, strong, w, color=C_STRONG, label="strong")
    a0.bar(pos + w, weak, w, color=C_WEAK, label="weak")
    a0.axhline(0, color="k", lw=0.6)
    a0.set_xticks(pos, TERMS)
    a0.set_ylabel(r"coefficient $\widehat{\xi}_k$")
    a0.set_ylim(-1.18, 0.32)
    a0.legend(loc="lower left", ncol=1)
    a0.set_title(r"$\sigma=0.05$", pad=3)
    panel(a0, "(a)")

    s = pd.read_csv(R / "burgers_noise_sweep" / "supports.csv")
    sigmas = [0.0, 0.01, 0.03, 0.05, 0.08]
    rows = []
    for meth, lab in [("strong_stlsq", "strong"), ("weak_stlsq", "weak")]:
        for sg in sigmas:
            g = s[(s.method == meth) & np.isclose(s.sigma, sg)].sort_values("term_index")
            rows.append((f"{lab}, $\\sigma={sg:g}$", as_bool(g.selected).values, meth))
    for i, (lab, selected, meth) in enumerate(rows):
        y = len(rows) - 1 - i
        for k in range(6):
            col = (C_STRONG if meth.startswith("strong") else C_WEAK) if selected[k] else "white"
            a1.add_patch(Rectangle((k, y), 1, 1, fc=col, ec="0.6", lw=0.4))
    for k in (4, 5):
        a1.add_patch(Rectangle((k, 0), 1, len(rows), fill=False, ec="k", lw=1.3))
    a1.axhline(5, color="k", lw=0.9)
    a1.set_xlim(0, 6)
    a1.set_ylim(0, len(rows))
    a1.set_xticks(np.arange(6) + 0.5, TERMS)
    a1.set_yticks(np.arange(len(rows)) + 0.5, [r[0] for r in rows][::-1])
    a1.tick_params(length=0)
    a1.grid(False)
    a1.set_title("selected terms", pad=3)
    panel(a1, "(b)", x=-0.42)
    save(fig, out, "fig03_coefficients_support")


# ----------------------------------------------------------------------------- Figs. 4-5
def _sweep(R: Path) -> pd.DataFrame:
    return metrics(R, "burgers_noise_sweep").sort_values("sigma")


def fig04_error_rollout(R: Path, out: Path) -> None:
    m = _sweep(R)
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(WIDTH, 2.0), constrained_layout=True)
    for meth, col, lab, mk in [("strong_stlsq", C_STRONG, "strong", "s"), ("weak_stlsq", C_WEAK, "weak", "o")]:
        g = m[m.method == meth]
        a0.semilogy(g.sigma, g.E_xi, marker=mk, color=col, label=lab)
        a1.semilogy(g.sigma, g.rollout_rmse_train, marker=mk, color=col, label=lab)
    a0.set_ylabel(r"coefficient error $E_\xi$")
    a1.set_ylabel(r"rollout RMSE, $t\in[0,1.2]$")
    for a, lab in [(a0, "(a)"), (a1, "(b)")]:
        a.set_xlabel(r"noise level $\sigma$")
        a.set_xticks(*SWEEP_TICKS)
        a.legend(loc="lower right")
        panel(a, lab, x=-0.22)
    save(fig, out, "fig04_error_rollout_vs_noise")


def fig05_residual_conditioning(R: Path, out: Path) -> None:
    m = _sweep(R)
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(WIDTH, 2.05), constrained_layout=True)
    for meth, col, lab, mk in [("strong_stlsq", C_STRONG, "strong", "s"), ("weak_stlsq", C_WEAK, "weak", "o")]:
        g = m[m.method == meth]
        a0.semilogy(g.sigma, g.residual_relative, marker=mk, color=col, label=lab)
        a1.semilogy(g.sigma, g.condition_true_support, marker=mk, color=col, label=rf"{lab}, $\kappa_\star$")
        a1.semilogy(g.sigma, g.condition_true_support_scaled, marker=mk, color=col, ls="--", mfc="white",
                     label=rf"{lab}, $\widetilde{{\kappa}}_\star$")
    a0.set_ylabel(r"relative residual $E_r$")
    a1.set_ylabel("condition number")
    a1.set_ylim(0.7, 3000)
    for a, lab in [(a0, "(a)"), (a1, "(b)")]:
        a.set_xlabel(r"noise level $\sigma$")
        a.set_xticks(*SWEEP_TICKS)
        panel(a, lab, x=-0.22)
    a0.legend(loc="lower right")
    a1.legend(loc="upper center", ncol=2, columnspacing=0.8, handlelength=1.8)
    save(fig, out, "fig05_residual_conditioning")


# ----------------------------------------------------------------------------- Fig. 6
def corr_label(v: float) -> str:
    """Correlation without the leading zero (".75", "-.37"), as is usual for
    quantities bounded by one; this keeps neighbouring cells apart. The digits
    are plain text, since mathtext spaces a period that does not follow a
    digit; only the minus sign is typeset in math mode."""
    a = abs(v)
    body = f"{a:.2f}" if round(a, 2) >= 1 else f"{a:.2f}"[1:]
    return (r"$-$" if v < 0 else "") + body


def fig06_correlation(R: Path, out: Path) -> None:
    cfg, spec, lib, methods = burgers_setup()
    U0 = np.load(R / "burgers_noise_sweep" / "clean_solution.npz", allow_pickle=True)["U_clean"]
    Ud = noisy_field(R, 0.05)
    from weak_sindy_robust.test_functions import test_function_config_from_method

    weak_cfg = test_function_config_from_method(methods["weak_stlsq"])
    mats = [
        (assemble_strong_system(U0, spec.grid, lib, methods["strong_stlsq"]).A, r"strong, clean data"),
        (assemble_strong_system(Ud, spec.grid, lib, methods["strong_stlsq"]).A, r"strong, $\sigma=0.05$"),
        (assemble_weak_system(Ud, spec.grid, lib, weak_cfg).A, r"weak, $\sigma=0.05$"),
    ]
    # The correlation matrix is symmetric with a unit diagonal, so only the strictly
    # lower triangle is drawn: rows u, ..., u_xx against columns 1, ..., uu_x.
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.05), constrained_layout=True)
    for k, (ax, (A, title)) in enumerate(zip(axes, mats)):
        n = np.linalg.norm(A, axis=0)
        C = ((A.T @ A) / np.outer(n, n))[1:, :-1]
        L = np.where(np.tril(np.ones_like(C, dtype=bool)), C, np.nan)
        im = ax.imshow(L, cmap="RdBu_r", vmin=-1, vmax=1)
        for i in range(5):
            for j in range(i + 1):
                v = 0.0 if abs(C[i, j]) < 0.005 else C[i, j]
                ax.text(j, i, corr_label(v), ha="center", va="center",
                        fontsize=7.5, color="white" if abs(v) > 0.6 else "black")
        ax.set_xticks(range(5), TERMS[:-1], fontsize=8)
        ax.set_yticks(range(5), TERMS[1:] if k == 0 else [], fontsize=8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(length=0)
        ax.grid(False)
        ax.set_title(title, pad=3)
        panel(ax, f"({'abc'[k]})", x=-0.3 if k == 0 else -0.08)
    cb = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.015, label=r"$\rho_{jk}$")
    cb.set_ticks([-1, -0.5, 0, 0.5, 1], labels=[r"$-$1", r"$-$.5", "0", ".5", "1"])
    save(fig, out, "fig06_library_correlation")


# ----------------------------------------------------------------------------- Fig. 7
def mc_table(R: Path, names: list[str], methods: list[str]) -> pd.DataFrame:
    rows = []
    frames = [metrics(R, n) for n in names if (R / n / "metrics.csv").exists()]
    m = pd.concat(frames, ignore_index=True)
    for (meth, sg), g in m[m.method.isin(methods)].groupby(["method", "sigma"]):
        E = g.E_xi.values
        q25, q75 = np.percentile(E, [25, 75])
        rows.append(dict(method=meth, sigma=sg, med=np.median(E), q25=q25, q75=q75,
                         exact=int(as_bool(g.support_exact).sum()), n=len(g),
                         rmse=np.nanmedian(g.rollout_rmse_train.values) if np.isfinite(g.rollout_rmse_train.values).any() else np.nan))
    return pd.DataFrame(rows).sort_values(["method", "sigma"])


def fig07_monte_carlo(R: Path, out: Path) -> None:
    t = mc_table(R, ["burgers_monte_carlo", "burgers_monte_carlo_high_noise"], ["strong_stlsq", "weak_stlsq"])
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(WIDTH, 2.1), constrained_layout=True)
    for meth, col, lab, mk in [("strong_stlsq", C_STRONG, "strong", "s"), ("weak_stlsq", C_WEAK, "weak", "o")]:
        g = t[t.method == meth]
        a0.fill_between(g.sigma, g.q25, g.q75, color=col, alpha=0.22, lw=0)
        a0.loglog(g.sigma, g.med, marker=mk, color=col, label=f"{lab}, median")
        a1.semilogx(g.sigma, 100 * g.exact / g.n, marker=mk, color=col, label=lab)
    for a in (a0, a1):
        a.axvspan(0.095, 1.05, color="0.9", lw=0, zorder=0)
        a.set_xlabel(r"noise level $\sigma$")
        a.set_xlim(0.0085, 1.15)
    a0.text(0.32, 1.5e-3, r"$\sigma>0.08$", ha="center", fontsize=7.5, color="0.35")
    a0.set_ylabel(r"$E_\xi$ (median, IQR band)")
    a0.set_ylim(1e-3, 2)
    a1.set_ylabel("exact support recovery (%)")
    a1.set_ylim(-5, 105)
    a0.legend(loc="center left")
    a1.legend(loc="center left")
    panel(a0, "(a)", x=-0.22)
    panel(a1, "(b)", x=-0.22)
    save(fig, out, "fig07_monte_carlo")


# ----------------------------------------------------------------------------- Fig. 8
def sensitivity_table(R: Path) -> pd.DataFrame:
    path = R / "burgers_sensitivity" / "sensitivity.csv"
    if path.exists():
        return pd.read_csv(path)
    cfg, spec, lib, methods = burgers_setup()
    Ud = noisy_field(R, 0.05)
    from weak_sindy_robust.test_functions import test_function_config_from_method

    rows = []

    def err(xi):
        return float(np.linalg.norm(xi - XI_STAR) / np.linalg.norm(XI_STAR))

    S_s = assemble_strong_system(Ud, spec.grid, lib, methods["strong_stlsq"])
    base_w = dict(methods["weak_stlsq"])
    S_w = assemble_weak_system(Ud, spec.grid, lib, test_function_config_from_method(base_w))
    for lam in [0.01, 0.02, 0.05, 0.1, 0.2, 0.4]:
        ms = dict(methods["strong_stlsq"], **{"lambda": lam})
        mw = dict(base_w, **{"lambda": lam})
        rows.append(dict(study="lambda", value=lam, formulation="strong", E_xi=err(fit_regressor(S_s.A, S_s.b, S_s.feature_names, ms).xi)))
        rows.append(dict(study="lambda", value=lam, formulation="weak", E_xi=err(fit_regressor(S_w.A, S_w.b, S_w.feature_names, mw).xi)))
    for c in [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]:
        for key, ref in [("ax", 0.90), ("at", 0.22)]:
            tf = dict(base_w["test_functions"], **{key: ref * c})
            mw = dict(base_w, test_functions=tf)
            S = assemble_weak_system(Ud, spec.grid, lib, test_function_config_from_method(mw))
            rows.append(dict(study=key, value=c, formulation="weak", E_xi=err(fit_regressor(S.A, S.b, S.feature_names, mw).xi)))
    df = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def fig08_sensitivity(R: Path, out: Path) -> None:
    d = sensitivity_table(R)
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(WIDTH, 2.05), constrained_layout=True)
    for form, col, mk in [("strong", C_STRONG, "s"), ("weak", C_WEAK, "o")]:
        g = d[(d.study == "lambda") & (d.formulation == form)]
        a0.loglog(g.value, g.E_xi, marker=mk, color=col, label=form)
    a0.axvline(0.1, color="0.4", lw=0.7, ls=":")
    a0.set_xlabel(r"sparsity threshold $\lambda$")
    a0.set_ylabel(r"$E_\xi$ at $\sigma=0.05$")
    a0.set_ylim(2e-3, 2)
    a0.legend(loc="center left")
    for key, col, mk, lab in [("ax", C_WEAK, "o", r"$a_x=c\,a_x^0$"), ("at", C_GREEN, "^", r"$a_t=c\,a_t^0$")]:
        g = d[d.study == key]
        a1.semilogy(g.value, g.E_xi, marker=mk, color=col, label=lab)
    a1.axvline(1.0, color="0.4", lw=0.7, ls=":")
    a1.set_xlabel(r"half-width scaling $c$")
    a1.set_ylabel(r"weak $E_\xi$ at $\sigma=0.05$")
    a1.set_ylim(2e-3, 2e-1)
    a1.legend(loc="upper center")
    panel(a0, "(a)", x=-0.22)
    panel(a1, "(b)", x=-0.22)
    save(fig, out, "fig08_sensitivity")


# ----------------------------------------------------------------------------- Fig. 9
BASELINE_LABELS = {
    "strong_stlsq_raw": "Strong STLSQ (raw)",
    "strong_savgol_stlsq": "Strong STLSQ + Savitzky-Golay",
    "strong_stlsq_spectral_filter": "Strong STLSQ + spectral filter",
    "strong_ridge_stlsq": "Strong ridge-STLSQ",
    "strong_sr3": "Strong SR3",
    "strong_elasticnet": "Strong elastic net",
    "weak_stlsq": "Weak STLSQ",
    "weak_sr3": "Weak SR3",
    "weak_stability": "Weak stability selection",
    "weak_constrained": "Weak STLSQ + diffusion projection",
}


def fig09_baselines(R: Path, out: Path) -> None:
    m = metrics(R, "burgers_baselines")
    m = m.set_index("method").loc[list(BASELINE_LABELS)]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.7), constrained_layout=True)
    y = np.arange(len(m))[::-1]
    cols = [C_STRONG if k.startswith("strong") else C_WEAK for k in m.index]
    ax.barh(y, m.E_xi.values, color=cols, height=0.62)
    ax.set_xscale("log")
    ax.set_xlim(2e-3, 8)
    ax.set_yticks(y, [BASELINE_LABELS[k] for k in m.index])
    ax.set_xlabel(r"relative coefficient error $E_\xi$ (log scale), $\sigma=0.05$")
    ax.grid(axis="y", visible=False)
    for yi, e, f1 in zip(y, m.E_xi.values, m.support_f1.values):
        ax.text(e * 1.12, yi, rf"$F_1={f1:.2f}$", va="center", fontsize=7.5)
    from matplotlib.patches import Patch

    ax.legend(handles=[Patch(color=C_STRONG, label="strong form"), Patch(color=C_WEAK, label="weak form")],
              loc="lower right")
    save(fig, out, "fig09_baselines")


# ----------------------------------------------------------------------------- Fig. 10
NOISE_LABELS = {
    "gaussian_iid": "Gaussian iid",
    "spatial_correlated_gaussian": "spatially correlated",
    "temporal_correlated_gaussian": "temporally correlated",
    "spatiotemporal_correlated_gaussian": "space-time correlated",
    "heteroscedastic_gaussian": "heteroscedastic",
    "impulsive_outliers": "impulsive outliers",
    "missing_data": r"missing data (5%)",
}


def fig10_noise_models_rollout(R: Path, out: Path) -> None:
    m = metrics(R, "burgers_noise_realistic")
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(WIDTH, 2.35), layout="constrained",
                                 gridspec_kw={"width_ratios": [1.25, 1.0]})
    keys = list(NOISE_LABELS)
    y = np.arange(len(keys))[::-1]
    h = 0.36
    for off, meth, col, lab in [(h / 2, "strong_stlsq_raw", C_STRONG, "strong STLSQ"), (-h / 2, "weak_stlsq", C_WEAK, "weak STLSQ")]:
        vals = [m[(m.method == meth) & (m.noise_type == k)].E_xi.values[0] for k in keys]
        a0.barh(y + off, vals, h, color=col, label=lab)
    a0.set_xscale("log")
    a0.set_xlim(2e-3, 2)
    a0.set_yticks(y, [NOISE_LABELS[k] for k in keys])
    a0.set_xlabel(r"$E_\xi$ (log scale)")
    a0.grid(axis="y", visible=False)
    a0.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, handlelength=1.2, columnspacing=0.9)
    panel(a0, "(a)", x=-0.62, y=1.1)

    for meth, col, lab in [("weak_stlsq", C_WEAK, "weak STLSQ"), ("strong_savgol_stlsq", C_STRONG, "strong + S-G")]:
        U, ref, x, t = rollout(R, "burgers_ood_rollout", meth, 0.05)
        err = np.sqrt(np.mean((U - ref) ** 2, axis=1))
        ok = np.isfinite(err) & (err < 1e3)
        a1.semilogy(t[ok], err[ok], color=col, label=lab)
        if not ok.all():
            tb = t[ok][-1]
            a1.plot(tb, min(err[ok][-1], 30), "x", color=col, ms=6, mew=1.4)
            a1.text(tb - 0.12, 4.0, f"blow-up\nat $t={tb:.2f}$", fontsize=7.5, color=col, ha="right", va="center")
    a1.axvspan(0, 1.2, color="0.88", lw=0, zorder=0)
    a1.text(0.6, 12, "fit\nwindow", ha="center", va="center", fontsize=7.5, color="0.3", linespacing=1.0)
    a1.set_xlim(0, 3)
    a1.set_ylim(1e-4, 5e1)
    a1.set_xlabel(r"$t$")
    a1.set_ylabel(r"RMSE$(t)$ of the rollout")
    a1.legend(loc="lower right", handlelength=1.4, borderaxespad=0.3)
    panel(a1, "(b)", x=-0.3, y=1.1)
    save(fig, out, "fig10_noise_models_rollout")


# ----------------------------------------------------------------------------- Fig. 11
COST_METHODS = {"strong_stlsq": "strong\nSTLSQ", "weak_stlsq_M_80": "weak\n$M=80$",
                "weak_stlsq_M_140": "weak\n$M=140$"}


def cost_table(R: Path) -> pd.DataFrame:
    """Assembly and sparse-fit times of the cost-scaling experiment (Table 11)."""
    t = pd.read_csv(R / "burgers_cost_scaling" / "runtimes.csv").set_index("method")
    t = t.loc[list(COST_METHODS)]
    return pd.DataFrame({"method": list(COST_METHODS.values()),
                         "assembly": t.runtime_assembly_sec.values, "fit": t.runtime_fit_sec.values})


def fig11_cost_admissibility(R: Path, out: Path) -> None:
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(WIDTH, 2.3), layout="constrained")
    cost = cost_table(R)
    pos = np.arange(3)
    w = 0.36
    a0.bar(pos - w / 2, cost.assembly, w, color=C_ORANGE, label="assembly")
    a0.bar(pos + w / 2, cost.fit, w, color=C_GREEN, label="sparse fit")
    a0.set_yscale("log")
    a0.set_ylim(3e-4, 1)
    a0.set_xticks(pos, cost.method)
    a0.set_ylabel("time (s)")
    a0.grid(axis="x", visible=False)
    a0.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, handlelength=1.2, columnspacing=1.2)
    panel(a0, "(a)", x=-0.25, y=1.1)

    c = coefficients(R, "burgers_monte_carlo")
    rng = np.random.default_rng(0)
    for k, (meth, col, lab) in enumerate([("strong_stlsq", C_STRONG, "strong"), ("weak_stlsq", C_WEAK, "weak")]):
        v = c[c.method == meth].coef_uxx.values
        a1.plot(v, k + rng.uniform(-0.18, 0.18, v.size), "o", ms=2.6, color=col, alpha=0.75, mew=0)
        # Each count is written on the row of its cloud: left of the weak
        # estimates, right of the strong ones.
        a1.text(0.064 if k else 0.006, k, f"{(v > 0).sum()}/{v.size} positive", va="center", fontsize=7.5,
                color=col, ha="right" if k else "left")
    a1.axvline(0, color="k", lw=0.8)
    a1.axvline(0.075, color=C_TRUE, lw=0.8, ls="--")
    a1.text(0.077, -0.42, r"$\nu=0.075$", ha="left", fontsize=7.5, color=C_TRUE)
    a1.set_yticks([0, 1], ["strong", "weak"])
    a1.set_ylim(-0.6, 1.8)
    a1.set_xlim(-0.012, 0.11)
    a1.set_xlabel(r"unprojected diffusion coefficient $\widehat{\xi}_{u_{xx}}$")
    a1.grid(axis="y", visible=False)
    panel(a1, "(b)", x=-0.2, y=1.1)
    save(fig, out, "fig11_cost_admissibility")


# ----------------------------------------------------------------------------- Fig. 12
def ns2d_spurious(R: Path, names: list[str], method: str) -> pd.DataFrame:
    """Per noise level: estimated diffusion coefficient and largest spurious coefficient (median, IQR)."""
    s = pd.concat([pd.read_csv(R / n / "supports.csv") for n in names], ignore_index=True)
    s = s[s.method == method]
    rows = []
    for (sg, seed), g in s.groupby(["sigma", "seed"]):
        nu = float(g[g.term == "lap_omega"].coefficient.values[0])
        spur = float(np.max(np.abs(g[~as_bool(g.true_active)].coefficient.values)))
        rows.append(dict(sigma=sg, nu=nu, spur=spur))
    d = pd.DataFrame(rows)
    q = lambda v, p: float(np.percentile(v, p))  # noqa: E731
    return d.groupby("sigma").agg(
        nu_med=("nu", "median"), nu_q25=("nu", lambda v: q(v, 25)), nu_q75=("nu", lambda v: q(v, 75)),
        sp_med=("spur", "median"), sp_q25=("spur", lambda v: q(v, 25)), sp_q75=("spur", lambda v: q(v, 75)),
    ).reset_index()


def fig12_vorticity(R: Path, out: Path) -> None:
    clean = np.load(R / "ns2d_vorticity_minimal" / "clean_solution.npz", allow_pickle=True)
    x, y, W = clean["x"], clean["y"], clean["U_clean"]
    # First Monte Carlo realization at the highest noise level (seed_start = 3000 in the configuration).
    W20 = noise_model_from_config({"type": "gaussian_iid", "sigma": 0.20}).apply(W, np.random.default_rng(3000))
    single = metrics(R, "ns2d_vorticity_minimal")
    mc_names = ["ns2d_vorticity_monte_carlo", "ns2d_vorticity_monte_carlo_high_noise"]
    mc = mc_table(R, mc_names, ["strong_stlsq_ns2d", "weak_stlsq_ns2d"])
    coef = coefficients(R, "ns2d_vorticity_minimal")
    sp = ns2d_spurious(R, mc_names, "weak_stlsq_ns2d")

    fig = plt.figure(figsize=(WIDTH, 3.7), constrained_layout=True)
    outer = fig.add_gridspec(2, 1)
    top = outer[0].subgridspec(1, 3)
    # The bottom row gives panel (f) more width, so that its legend fits inside.
    bottom = outer[1].subgridspec(1, 3, width_ratios=[1.0, 0.85, 1.3])
    vmax = float(np.max(np.abs(W[-1])))
    field_axes = []
    for k, (F, title) in enumerate([(W[-1], "clean"), (W20[-1], r"$\sigma=0.20$")]):
        a = fig.add_subplot(top[0, k])
        im = a.pcolormesh(x, y, F, cmap="RdBu_r", vmin=-vmax, vmax=vmax, shading="auto", rasterized=True)
        a.set_aspect("equal")
        a.set_title(title, pad=3)
        a.set_xticks([0, np.pi, 2 * np.pi], ["0", r"$\pi$", r"$2\pi$"])
        a.set_yticks([0, np.pi, 2 * np.pi], ["0", r"$\pi$", r"$2\pi$"] if k == 0 else [])
        a.set_xlabel(r"$x$")
        if k == 0:
            a.set_ylabel(r"$y$")
        a.grid(False)
        panel(a, f"({'ab'[k]})", x=-0.3 if k == 0 else -0.18)
        field_axes.append(a)
    fig.colorbar(im, ax=field_axes, shrink=0.85, pad=0.02, label=r"$\omega$")

    a3 = fig.add_subplot(top[0, 2])
    terms = [("coef_uomega_x", r"$u\omega_x$", 1.0), ("coef_vomega_y", r"$v\omega_y$", 1.0),
             ("coef_lap_omega", r"$10^3\Delta\omega$", 1e3)]
    sel = coef[np.isclose(coef.sigma, 0.05)]
    true = np.array([-1.0, -1.0, 1.0])
    vals = {meth: np.array([sel[sel.method == meth][k].values[0] * f for k, _, f in terms])
            for meth in ["strong_stlsq_ns2d", "weak_stlsq_ns2d"]}
    pos = np.arange(3)
    w = 0.26
    a3.barh(pos - w, true, w, color=C_TRUE, label="reference")
    a3.barh(pos, vals["strong_stlsq_ns2d"], w, color=C_STRONG, label="strong")
    a3.barh(pos + w, vals["weak_stlsq_ns2d"], w, color=C_WEAK, label="weak")
    a3.axvline(0, color="k", lw=0.6)
    a3.set_yticks(pos, [t[1] for t in terms])
    a3.invert_yaxis()
    a3.set_xlabel(r"coefficient, $\sigma=0.05$")
    a3.set_xlim(-1.25, 1.25)
    a3.grid(axis="y", visible=False)
    for yy, lab, col in [(-w, "reference", C_TRUE), (0.0, "strong", C_STRONG), (w, "weak", C_WEAK)]:
        a3.text(0.06, yy, lab, va="center", ha="left", fontsize=7.5, color=col)
    panel(a3, "(c)", x=-0.42)

    a = fig.add_subplot(bottom[0, 0])
    a2 = fig.add_subplot(bottom[0, 1])
    for meth, col, lab, mk in [("strong_stlsq_ns2d", C_STRONG, "strong", "s"), ("weak_stlsq_ns2d", C_WEAK, "weak", "o")]:
        s0 = single[(single.method == meth) & np.isclose(single.sigma, 0.0)]
        g = mc[mc.method == meth]
        sig = np.r_[0.0, g.sigma.values]
        med = np.r_[s0.E_xi.values, g.med.values]
        a.semilogy(sig, med, marker=mk, color=col, label=lab)
        a.fill_between(g.sigma, g.q25, g.q75, color=col, alpha=0.22, lw=0)
        rate = np.r_[100.0 * as_bool(s0.support_exact).values, 100 * g.exact.values / g.n.values]
        a2.plot(sig, rate, marker=mk, color=col, label=lab)
    a.set_xlabel(r"noise level $\sigma$")
    a.set_ylabel(r"$E_\xi$ (median, IQR)")
    a.legend(loc="center right")
    a2.set_xlabel(r"noise level $\sigma$")
    a2.set_ylabel("exact support (%)")
    a2.set_ylim(-5, 105)
    panel(a, "(d)", x=-0.42)
    panel(a2, "(e)", x=-0.36)

    a4 = fig.add_subplot(bottom[0, 2])
    a4.fill_between(sp.sigma, sp.nu_q25, sp.nu_q75, color=C_WEAK, alpha=0.22, lw=0)
    a4.semilogy(sp.sigma, sp.nu_med, marker="o", color=C_WEAK, label=r"$\widehat{\nu}$")
    spur_lo = np.maximum(sp.sp_q25, 1e-6)
    a4.fill_between(sp.sigma, spur_lo, sp.sp_q75, color="0.5", alpha=0.25, lw=0)
    a4.semilogy(sp.sigma, np.maximum(sp.sp_med, 1e-6), marker="D", ms=3.2, color="0.35",
                label="largest spurious\n" + r"$|\widehat{\xi}_k|$")
    a4.axhline(8e-4, color="k", lw=0.7, ls="--")
    # Medians with interquartile bands, named in a legend placed in the empty
    # lower part of the panel; the threshold is named in the right margin.
    a4.text(1.03, 8e-4, r"$\tau_s$", transform=a4.get_yaxis_transform(), ha="left", va="center", fontsize=8)
    a4.legend(loc="lower right", handlelength=1.3, borderaxespad=0.3, labelspacing=0.4)
    a4.set_ylim(1e-5, 6e-3)
    a4.set_xlabel(r"noise level $\sigma$")
    a4.set_ylabel("weak coefficient size")
    panel(a4, "(f)", x=-0.42)
    save(fig, out, "fig12_vorticity")


# ----------------------------------------------------------------------------- Figs. 13-15
def fig13_rollout_residual(R: Path, out: Path) -> None:
    U, ref, x, t = rollout(R, "burgers_noise_sweep", "weak_stlsq", 0.05)
    if ref is None:
        ref = np.load(R / "burgers_noise_sweep" / "clean_solution.npz", allow_pickle=True)["U_clean"]
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(WIDTH, 2.0), constrained_layout=True)
    vmax = float(np.max(np.abs(ref)))
    im0 = a0.pcolormesh(x, t, U, cmap="RdBu_r", vmin=-vmax, vmax=vmax, shading="auto", rasterized=True)
    R_ = 100.0 * (U - ref)
    r = float(np.max(np.abs(R_)))
    im1 = a1.pcolormesh(x, t, R_, cmap="PuOr_r", vmin=-r, vmax=r, shading="auto", rasterized=True)
    fig.colorbar(im0, ax=a0, pad=0.02, label=r"$u^{\mathrm{model}}$")
    fig.colorbar(im1, ax=a1, pad=0.02, label=r"$10^{2}\,(u^{\mathrm{model}}-u^{\mathrm{ref}})$")
    for a, lab, title in [(a0, "(a)", "weak model rollout"), (a1, "(b)", "rollout residual")]:
        a.set_xlabel(r"$x$")
        a.set_ylabel(r"$t$")
        a.set_xticks([0, np.pi, 2 * np.pi], ["0", r"$\pi$", r"$2\pi$"])
        a.set_title(title, pad=3)
        a.grid(False)
        panel(a, lab, x=-0.3)
    save(fig, out, "fig13_rollout_residual")


def fig14_energy_spectrum(R: Path, out: Path) -> None:
    Uw, ref, x, t = rollout(R, "burgers_noise_sweep", "weak_stlsq", 0.05)
    Us, _, _, _ = rollout(R, "burgers_noise_sweep", "strong_stlsq", 0.05)
    if ref is None:
        ref = np.load(R / "burgers_noise_sweep" / "clean_solution.npz", allow_pickle=True)["U_clean"]
    dx = x[1] - x[0]
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(WIDTH, 2.05), constrained_layout=True)
    for F, col, lab, ls in [(ref, C_TRUE, "reference", "-"), (Uw, C_WEAK, "weak model", "--"), (Us, C_STRONG, "strong model", ":")]:
        a0.plot(t, 0.5 * np.sum(F**2, axis=1) * dx, color=col, ls=ls, label=lab)
        spec = np.abs(np.fft.rfft(F[-1])) ** 2 / x.size**2
        k = np.arange(spec.size)
        a1.loglog(k[1:], spec[1:], color=col, ls=ls, label=lab)
    a0.set_xlabel(r"$t$")
    a0.set_ylabel(r"kinetic energy $\mathcal{E}(t)$")
    a0.legend(loc="lower left")
    a1.set_xlabel(r"wavenumber $k$")
    a1.set_ylabel(r"$|\hat{u}_k(T)|^2$")
    a1.set_ylim(1e-16, 1)
    panel(a0, "(a)", x=-0.24)
    panel(a1, "(b)", x=-0.24)
    save(fig, out, "fig14_energy_spectrum")


def fig15_pod(R: Path, out: Path) -> None:
    Uw, ref, x, t = rollout(R, "burgers_noise_sweep", "weak_stlsq", 0.05)
    Us, _, _, _ = rollout(R, "burgers_noise_sweep", "strong_stlsq", 0.05)
    if ref is None:
        ref = np.load(R / "burgers_noise_sweep" / "clean_solution.npz", allow_pickle=True)["U_clean"]
    mean = ref.mean(axis=0)
    _, _, Vt = np.linalg.svd(ref - mean, full_matrices=False)
    modes = Vt[:2].T
    fig, ax = plt.subplots(figsize=(3.1, 2.45), constrained_layout=True)
    for F, col, lab, ls in [(ref, C_TRUE, "reference", "-"), (Uw, C_WEAK, "weak model", "--"), (Us, C_STRONG, "strong model", ":")]:
        a = (F - mean) @ modes
        ax.plot(a[:, 0], a[:, 1], color=col, ls=ls, label=lab, lw=1.4 if ls == "-" else 1.2)
        ax.plot(a[-1, 0], a[-1, 1], "o", color=col, ms=3.5)
    a0 = (ref[0] - mean) @ modes
    ax.plot(a0[0], a0[1], "s", color="k", ms=3.5)
    ax.annotate(r"$t=0$", xy=(a0[0], a0[1]), xytext=(6, -2), textcoords="offset points", fontsize=7.5)
    ax.set_xlabel(r"POD coefficient $a_1(t)$")
    ax.set_ylabel(r"POD coefficient $a_2(t)$")
    ax.legend(loc="best")
    save(fig, out, "fig15_pod_phase")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default=str(ROOT / "results"))
    parser.add_argument("--out", default=str(ROOT / "results" / "paper_figures"))
    parser.add_argument("--only", nargs="*", default=None)
    args = parser.parse_args()
    R, out = Path(args.results), Path(args.out)
    jobs = {
        "1": lambda: fig01_fields(R, out),
        "2": lambda: fig02_test_functions(out),
        "3": lambda: fig03_coefficients_support(R, out),
        "4": lambda: fig04_error_rollout(R, out),
        "5": lambda: fig05_residual_conditioning(R, out),
        "6": lambda: fig06_correlation(R, out),
        "7": lambda: fig07_monte_carlo(R, out),
        "8": lambda: fig08_sensitivity(R, out),
        "9": lambda: fig09_baselines(R, out),
        "10": lambda: fig10_noise_models_rollout(R, out),
        "11": lambda: fig11_cost_admissibility(R, out),
        "12": lambda: fig12_vorticity(R, out),
        "13": lambda: fig13_rollout_residual(R, out),
        "14": lambda: fig14_energy_spectrum(R, out),
        "15": lambda: fig15_pod(R, out),
    }
    for key, job in jobs.items():
        if args.only and key not in args.only:
            continue
        job()
        print(f"figure {key} done", flush=True)


if __name__ == "__main__":
    main()
