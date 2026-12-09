import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")     # half of the CPU: other computations can run at the same time
os.environ.setdefault("OMP_NUM_THREADS", "4")
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import source_twospike as sts       # theory
import source_plots as sp           # simulations
import source_style as ss           # style of the figures (report / presentation)
# Section "optimal parameters": each method tuned on the unbiased loss L_eval = -2 (lam1 m1^2 + lam2 m2^2) + const.
#   tuned(vary): report fig. 8, one figure with 3 panels: L* - const, alpha* (naive), mu_R* (A, B)
#   gap_AB(rhos): report fig. 9 for A vs B (theory): Delta = L*_A - L*_B in the (lam1, lam2) plane
# Method B with the new convention: A_- = Y2 - 2 mu_R^B F1 (mu = -mu_R^B in TwoSpikes).
# Simulations and theory maps are cached in results_final/cache/ (npz).

DIR_PLOTS = "results_final"
DIR_CACHE = os.path.join(DIR_PLOTS, "cache")
os.makedirs(DIR_CACHE, exist_ok=True)

LAM1, LAM2, RHO = 3.0, 2.0, 0.2          # as in the report
N, REPS = 400, 10
ALPHAS = np.linspace(0.0, 1.0, 21)
MUS = np.geomspace(0.02, 1000, 29)         # up to 1e3: mu_R^B* goes up to ~1e3
VALUES = {"lam1": np.linspace(0.5, 4, 9), "lam2": np.linspace(0.5, 4, 9), "rho": np.linspace(0.0, 0.95, 9)}
LABEL = {"lam1": r"$\lambda_1$", "lam2": r"$\lambda_2$", "rho": r"$\rho$"}


def cached(name, x, compute):
    """compute() saved in DIR_CACHE/name.npz, reused if the grid x is the same."""
    cache = os.path.join(DIR_CACHE, f"{name}.npz")
    if os.path.exists(cache) and np.array_equal(np.load(cache)["x"], x):
        return np.load(cache)["out"]
    out = compute()
    np.savez(cache, x=x, out=out)
    return out


def fixed(vary):
    p = dict(lam1=LAM1, lam2=LAM2, rho=RHO)
    return {k: v for k, v in p.items() if k != vary}


# ---------------------------------------------------------------- fig. 8: tuned loss and tuned parameters
def sims_tuned(vary):
    """sp.tuning_losses_sweep, cached: {"naive": (len(values), REPS, len(ALPHAS)), "A", "B": (..., len(MUS))}."""
    x = np.concatenate([VALUES[vary], ALPHAS, MUS])
    tag = "_".join(f"{k}={v}" for k, v in fixed(vary).items())
    out = cached(f"tuned_vs_{vary}_{tag}_n={N}_M={REPS}", x,
                 lambda: np.concatenate(sp.tuning_losses_sweep(vary, VALUES[vary], N, LAM1, LAM2, RHO, ALPHAS, MUS, REPS), axis=-1))
    na = len(ALPHAS)
    return {"naive": out[..., :na], "A": out[..., na:na + len(MUS)], "B": out[..., na + len(MUS):]}


def theory_tuned(vary, xt):
    """Theory (L*, param*) along xt: naive (alpha*), A (mu_R^A*), B (mu_R^B* > 0). Cached: (len(xt), 6)."""
    def compute():
        T = np.zeros((len(xt), 6))
        for j, v in enumerate(xt):
            p = dict(lam1=LAM1, lam2=LAM2, rho=RHO)
            p[vary] = v
            l1, l2, r = p["lam1"], p["lam2"], p["rho"]
            T[j, 0:2] = sts.loss_tuned_naive_theory_refined(l1, l2, r)
            T[j, 2:4] = sts.loss_tuned_A_theory_refined(l1, l2, r)
            Lb, mb = sts.loss_tuned_B_theory_safe(l1, l2, r, None)
            T[j, 4:6] = Lb, abs(mb)
        return T
    tag = "_".join(f"{k}={v}" for k, v in fixed(vary).items())
    return cached(f"theory_tuned_vs_{vary}_{tag}", xt, compute)


def tuned(vary, mode="report"):
    """One figure, 3 panels: (a) L_eval* - const (simulation: mean +- std/sqrt(M) at the best grid point, theory: lines,
    reference -2 theta_+), (b) alpha* of the naive method, (c) mu_R* of methods A and B (log scale)."""
    ss.set_style(mode)
    x, S = VALUES[vary], sims_tuned(vary)
    xt = np.linspace(x[0], x[-1], 40)
    T = theory_tuned(vary, xt)
    fig, (ax_L, ax_a, ax_m) = ss.figure(ncols=3, aspect=1.0)
    pars = [dict(dict(lam1=LAM1, lam2=LAM2, rho=RHO), **{vary: v}) for v in xt]
    ax_L.plot(xt, [-2 * sts.eigval_P(p["lam1"], p["lam2"], p["rho"])[0] for p in pars], color="#888888", ls="--")
    for k, m in enumerate(("naive", "A", "B")):
        st = ss.METHOD[m]
        grid = ALPHAS if m == "naive" else MUS
        mean, err = S[m].mean(1), S[m].std(1) / np.sqrt(REPS)
        best = np.argmin(mean, axis=1)
        idx = np.arange(len(x))
        ax_L.errorbar(x, mean[idx, best], err[idx, best], color=st["color"], marker=st["marker"], ls="none")
        ax_L.plot(xt, T[:, 2 * k], color=st["color"])
        ax_p = ax_a if m == "naive" else ax_m
        ax_p.plot(x, grid[best], color=st["color"], marker=st["marker"], ls="none")
        ax_p.plot(xt, T[:, 2 * k + 1], color=st["color"])
    ax_m.set_yscale("log")
    ax_a.set_ylim(-0.02, 1.02)
    for ax in (ax_L, ax_a, ax_m):
        ax.set_xlabel(LABEL[vary])
    ax_L.set_ylabel(r"$\mathcal{L}_{\mathrm{eval}}^* - \mathrm{const}$")
    ax_a.set_ylabel(r"$\alpha^*$ (naive)")
    ax_m.set_ylabel(r"$\mu_R^*$ (A, B)")
    fig.suptitle(", ".join(f"{LABEL[k][:-1]} = {v}$" for k, v in fixed(vary).items()))
    handles = [plt.Line2D([], [], color=ss.METHOD[m]["color"], marker=ss.METHOD[m]["marker"], ls="-",
                          label=ss.METHOD[m]["label"]) for m in ("naive", "A", "B")]
    handles += [plt.Line2D([], [], color=ss.INK, marker="o", ls="none", label=f"simulation ($n={N}$, {REPS} samples)"),
                plt.Line2D([], [], color=ss.INK, ls="-", label="theory"),
                plt.Line2D([], [], color="#888888", ls="--", label=r"$-2\theta_+$")]
    fig.legend(handles=handles, loc="outside lower center", ncol=3)
    ss.panel_labels([ax_L, ax_a, ax_m])
    tag = "_".join(f"{k}={v}" for k, v in fixed(vary).items())
    ss.save(fig, f"loss_tuned_vs_{vary}_{tag}_n={N}_{mode}", DIR_PLOTS)


# ---------------------------------------------------------------- fig. 9 for A vs B (theory)
LAM_RANGE, NPTS, LEVEL = (0.1, 3.0), 91, 0.01


def tuned_map(method, rho):
    """Theoretical L*(lam1, lam2) of method "naive", "A" or "B" on the LAM_RANGE grid, shape (lam2, lam1). Cached."""
    lams = np.linspace(*LAM_RANGE, NPTS)
    if method == "naive":
        tuned_fn = lambda l1, l2: sts.loss_tuned_naive_theory_refined(l1, l2, rho)[0]
    elif method == "A":
        tuned_fn = lambda l1, l2: sts.loss_tuned_A_theory_refined(l1, l2, rho)[0]
    else:
        tuned_fn = lambda l1, l2: sts.loss_tuned_B_theory_safe(l1, l2, rho, None)[0]
    return cached(f"theory_tuned_map_{method}_rho={rho}_{LAM_RANGE}_{NPTS}", lams,
                  lambda: np.array([[tuned_fn(l1, l2) for l1 in lams] for l2 in lams]))


SHORT = {"naive": "naive", "A": "A", "B": "B"}


def gap(m_ref, m_new, rhos=(0.1, 0.2, 0.3), mode="report"):
    """Delta = L*_{m_ref} - L*_{m_new} in the (lam1, lam2) plane, one panel per rho. Delta > 0 (blue): m_new better,
    Delta < 0 (red): m_ref better. Lines: Delta = +-LEVEL, BBP thresholds lam1 = 1, lam2 = 1."""
    ss.set_style(mode)
    lams = np.linspace(*LAM_RANGE, NPTS)
    D = np.array([tuned_map(m_ref, r) - tuned_map(m_new, r) for r in rhos])
    for r, Dk in zip(rhos, D):
        print(f"{m_ref} - {m_new}, rho = {r}: Delta in [{Dk.min():.4f}, {Dk.max():.4f}]")
    vclip = max(np.abs(D).max(), 1e-6)
    norm = TwoSlopeNorm(vmin=-vclip, vcenter=0.0, vmax=vclip)
    fig, axes = ss.figure(ncols=len(rhos), aspect=1.0, sharex=True, sharey=True)
    for ax, rho, Dk in zip(axes, rhos, D):
        im = ax.pcolormesh(lams, lams, Dk, cmap="RdBu", norm=norm, shading="auto", rasterized=True)
        if Dk.min() < -LEVEL:
            ax.contour(lams, lams, Dk, levels=[-LEVEL], colors=ss.INK, linestyles="--", linewidths=0.8)
        if Dk.max() > LEVEL:
            ax.contour(lams, lams, Dk, levels=[LEVEL], colors=ss.INK, linestyles="-", linewidths=0.8)
        ax.axvline(1, color="#888888", ls=":", lw=0.8)
        ax.axhline(1, color="#888888", ls=":", lw=0.8)
        ax.set_title(rf"$\rho = {rho}$")
        ax.set_xlabel(r"$\lambda_1$")
        ax.set_aspect("equal")
        ax.grid(False)
    axes[0].set_ylabel(r"$\lambda_2$")
    a, b = SHORT[m_ref], SHORT[m_new]
    fig.colorbar(im, ax=list(axes), shrink=0.8,
                 label=rf"$\Delta = \mathcal{{L}}^*_{{\mathrm{{{a}}}}} - \mathcal{{L}}^*_{{\mathrm{{{b}}}}}$")
    handles = [plt.Line2D([], [], color=ss.INK, ls="-", lw=0.8, label=rf"$\Delta = +{LEVEL}$ ({b} better)"),
               plt.Line2D([], [], color=ss.INK, ls="--", lw=0.8, label=rf"$\Delta = -{LEVEL}$ ({a} better)"),
               plt.Line2D([], [], color="#888888", ls=":", lw=0.8, label=r"BBP threshold $\lambda_1 = 1$, $\lambda_2 = 1$")]
    fig.legend(handles=handles, loc="outside lower center", ncol=3)
    ss.panel_labels(axes)
    tag = "_".join(f"{r}" for r in rhos)
    ss.save(fig, f"heatmap_gap_{m_ref}_{m_new}_rho={tag}_lam_max={LAM_RANGE[1]}_{mode}", DIR_PLOTS)


def gap_AB(rhos=(0.1, 0.2, 0.3), mode="report"):
    gap("A", "B", rhos, mode)


# ---------------------------------------------------------------- heat maps of m1, m2 at the tuned parameter, (lam1, rho) plane
LAM2_HEAT, N_HEAT, REPS_HEAT = 3.0, 500, 5          # as the untuned heat maps (plot_maker_methods.py)
LAM1_HEAT = np.linspace(0.5, 4, 30)
RHO_HEAT = np.linspace(0, 1, 30)
LAM1_FINE = np.linspace(0.5, 4, 120)
RHO_FINE = np.linspace(0, 1, 120)
LEVELS = (0.2, 0.4, 0.6, 0.8, 0.95)


def tuned_theory_grid(lam1_values, rho_values):
    """Theory at each (rho, lam1): [alpha*, mu_A*, mu_B* (> 0), m1, m2 naive, m1, m2 A, m1, m2 B], tuned on the
    unbiased loss. Array (len(rho), len(lam1), 9). Cached."""
    def compute():
        T = np.zeros((len(rho_values), len(lam1_values), 9))
        for i, r in enumerate(rho_values):
            for j, l1 in enumerate(lam1_values):
                al = sts.loss_tuned_naive_theory_refined(l1, LAM2_HEAT, r)[1]
                muA = sts.loss_tuned_A_theory_refined(l1, LAM2_HEAT, r)[1]
                muB = abs(sts.loss_tuned_B_theory_safe(l1, LAM2_HEAT, r, None)[1])
                T[i, j] = [al, muA, muB, *sts.naive_theory(al, l1, LAM2_HEAT, r)[:2],
                           *sts.methodA_theory(muA, l1, LAM2_HEAT, r)[:2],
                           *sts.overlap_B_theory_signed(l1, LAM2_HEAT, r, muB, None, -1)]
        return T
    x = np.concatenate([lam1_values, rho_values])
    return cached(f"theory_tuned_grid_lam2={LAM2_HEAT}_{len(lam1_values)}x{len(rho_values)}", x, compute)


def sims_tuned_heat():
    """Simulated overlaps at the theoretical tuned parameters on LAM1_HEAT x RHO_HEAT: (len(rho), len(lam1), 6)."""
    params = tuned_theory_grid(LAM1_HEAT, RHO_HEAT)[..., :3]
    x = np.concatenate([LAM1_HEAT, RHO_HEAT])
    return cached(f"sims_tuned_heat_lam2={LAM2_HEAT}_n={N_HEAT}_M={REPS_HEAT}", x,
                  lambda: sp.tuned_overlaps_grid(LAM1_HEAT, RHO_HEAT, LAM2_HEAT, params, N_HEAT, REPS_HEAT))


def heat_tuned(method, k, mode="report"):
    """Heat map of the simulated m_k at the tuned parameter (grey), red: level lines of the theory."""
    ss.set_style(mode)
    off = {"naive": 0, "A": 2, "B": 4}[method]
    Z = sims_tuned_heat()[..., off + k - 1]
    T = tuned_theory_grid(LAM1_FINE, RHO_FINE)[..., 3 + off + k - 1]
    fig, ax = ss.figure(width=0.7, aspect=0.85)
    im = ax.pcolormesh(LAM1_HEAT, RHO_HEAT, Z, cmap="Greys", vmin=0, vmax=1, shading="nearest")
    fig.colorbar(im, ax=ax, label=rf"$m_{k}$ (simulation)")
    cs = ax.contour(LAM1_FINE, RHO_FINE, T, levels=list(LEVELS), colors=ss.COLORS[5], linewidths=1.0)
    ax.clabel(cs, fontsize=7)
    ax.plot([], [], color=ss.COLORS[5], lw=1.0, label=rf"theory $m_{k}$")
    ax.grid(False)
    ax.set_xlabel(r"$\lambda_1$")
    ax.set_ylabel(r"$\rho$")
    par = {"naive": r"$\alpha = \alpha^*$", "A": r"$\mu_R^A = \mu_R^{A*}$", "B": r"$\mu_R^B = \mu_R^{B*}$"}[method]
    ax.set_title(f"{ss.METHOD[method]['label']}, tuned ({par}), " + rf"$\lambda_2 = {LAM2_HEAT}$")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center")
    ss.save(fig, f"heat_tuned_{method}_m{k}_lam2={LAM2_HEAT}_n={N_HEAT}_{mode}", DIR_PLOTS)


# ---------------------------------------------------------------- theory heat map of m1, m2 of tuned A, (lam1, lam2) plane
RHO_SMALL, LAM_SMALL, NPTS_SMALL = 0.1, (0.0, 1.5), 91


def overlap_map(method, rho):
    """Theoretical (m1, m2) of method "naive" (at alpha*) or "A" (at mu_R^A*), tuned on the unbiased loss,
    on the LAM_SMALL grid. Array (lam2, lam1, 2). Cached."""
    lams = np.linspace(*LAM_SMALL, NPTS_SMALL)

    def m_tuned(l1, l2):
        if method == "naive":
            al = sts.loss_tuned_naive_theory_refined(l1, l2, rho)[1]
            return sts.naive_theory(al, l1, l2, rho)[:2]
        muA = sts.loss_tuned_A_theory_refined(l1, l2, rho)[1]
        return sts.methodA_theory(muA, l1, l2, rho)[:2]
    name = "theory_overlap_A_map" if method == "A" else f"theory_overlap_{method}_map"
    return cached(f"{name}_rho={rho}_{LAM_SMALL}_{NPTS_SMALL}", lams,
                  lambda: np.array([[m_tuned(l1, l2) for l1 in lams] for l2 in lams]))


def heat_small(method, k, rho=RHO_SMALL, mode="report"):
    """Theory heat map of m_k of tuned method "naive" or "A" in the (lam1, lam2) plane, with level lines and BBP thresholds."""
    ss.set_style(mode)
    lams = np.linspace(*LAM_SMALL, NPTS_SMALL)
    Z = overlap_map(method, rho)[..., k - 1]
    fig, ax = ss.figure(width=0.7, aspect=0.85)
    im = ax.pcolormesh(lams, lams, Z, cmap="Greys", vmin=0, vmax=1, shading="auto", rasterized=True)
    fig.colorbar(im, ax=ax, label=rf"$m_{k}$ (theory)")
    cs = ax.contour(lams, lams, Z, levels=list(LEVELS), colors=ss.COLORS[5], linewidths=1.0)
    ax.clabel(cs, fontsize=7)
    ax.axvline(1, color="#888888", ls=":", lw=0.8)
    ax.axhline(1, color="#888888", ls=":", lw=0.8)
    ax.plot([], [], color=ss.COLORS[5], lw=1.0, label=rf"level lines of $m_{k}$")
    ax.plot([], [], color="#888888", ls=":", lw=0.8, label=r"BBP threshold $\lambda_1 = 1$, $\lambda_2 = 1$")
    ax.set_xlabel(r"$\lambda_1$")
    ax.set_ylabel(r"$\lambda_2$")
    ax.set_aspect("equal")
    ax.grid(False)
    par = r"$\alpha = \alpha^*$" if method == "naive" else r"$\mu_R^A = \mu_R^{A*}$"
    ax.set_title(f"{ss.METHOD[method]['label']}, tuned ({par}), " + rf"$\rho = {rho}$")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=2)
    ss.save(fig, f"heat_theory_tuned_{method}_m{k}_rho={rho}_lam_max={LAM_SMALL[1]}_{mode}", DIR_PLOTS)


# ---------------------------------------------------------------- fig. 7: biased / unbiased loss vs alpha (naive) or mu_R (A, B)
# Same as plot_maker_cel.loss_naive_vs_alpha / loss_fisher_vs_mu (functions reused), but method B with A_-
# (simulations with mu = -mu_R^B, theory overlap_B_theory_signed(..., sign=-1)) and a mu_R grid up to 1e3 for B.
import plot_maker_cel as pmc

LOSS_PAR = dict(n=800, lam1=3.0, lam2=2.0, rho=0.5, M=20)
LOSS_GRID = {"naive": np.linspace(0.0, 1.0, 26), "A": np.geomspace(0.02, 5, 26), "B": np.geomspace(0.02, 1000, 31)}


def loss_vs_param(method, mode="report"):
    """Biased loss, unbiased loss (fresh noise), -2 sum lam_l m_l^2 (num. and theory) vs alpha (naive) or mu_R (A, B),
    with the minimiser of every curve. Same M samples for every value of the parameter. Cached."""
    ss.set_style(mode)
    n, lam1, lam2, rho, M = (LOSS_PAR[k] for k in ("n", "lam1", "lam2", "rho", "M"))
    x = LOSS_GRID[method]
    tag = f"lam1={lam1}_lam2={lam2}_rho={rho}"
    if method == "naive":
        sims = cached(f"sims_loss_naive_vs_alpha_{tag}_n={n}_M={M}", x, lambda: pmc._sims_naive(n, lam1, lam2, rho, M, x))
        x_th = np.linspace(0, 1, 501)
        th = np.array([sts.losses_theory(*sts.naive_theory(a, lam1, lam2, rho), lam1, lam2) for a in x_th]).T
    else:
        sign = 1 if method == "A" else -1                     # method B: mu = -mu_R^B (A_-)
        sims = cached(f"sims_loss_{method}_vs_mu_{tag}_n={n}_M={M}", x,
                      lambda: pmc._sims_fisher(method, n, lam1, lam2, rho, M, sign * x))
        x_th = np.geomspace(x[0], x[-1], 501)
        if method == "A":
            th = np.array([sts.losses_theory(*sts.methodA_theory(m, lam1, lam2, rho), lam1, lam2) for m in x_th]).T
        else:
            ov = np.array([sts.overlap_B_theory_signed(lam1, lam2, rho, m, None, -1) for m in x_th])
            th = (-2 * (lam1 * ov[:, 0] ** 2 + lam2 * ov[:, 1] ** 2), None)     # no biased-loss theory for B
    print(f"{method}:")
    fig, ax = ss.figure(width=0.7, aspect=1.0)
    if method == "naive":
        pmc._plot_losses(ax, x, sims, x_th, th, r"$\alpha$", r"\alpha")
    else:
        pmc._plot_losses(ax, x, sims, x_th, th, rf"$\mu_R^{method}$", r"{\mu_R}")
        ax.set_xscale("log")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=1)
    name = "alpha" if method == "naive" else "mu"
    ss.save(fig, f"loss_biased_{method}_vs_{name}_{tag}_n={n}_{mode}", DIR_PLOTS)


if __name__ == "__main__":
    # python plot_maker_section6.py              -> all (report style)
    # python plot_maker_section6.py gap slides   -> only the gap heat maps, presentation style
    # todo: gap (A vs B), gap_naive (naive vs A), heat_tuned, heat_small (theory m1, m2 of tuned naive / A, rho = 0.1, 0.5),
    #       loss_param (fig. 7: losses vs alpha / mu_R), tuned (fig. 8)
    args = sys.argv[1:]
    mode = "presentation" if "slides" in args else "report"
    todo = [a for a in args if a != "slides"] or ["gap", "gap_naive", "heat_tuned", "heat_small", "loss_param", "tuned"]
    for rhos in ((0.1, 0.2, 0.3), (0.5, 0.7, 0.9)):
        if "gap" in todo: gap("A", "B", rhos, mode)
        if "gap_naive" in todo: gap("naive", "A", rhos, mode)
    if "heat_tuned" in todo:
        for method in ("naive", "A", "B"):
            for k in (1, 2):
                heat_tuned(method, k, mode)
    if "heat_small" in todo:
        for method, rho in (("A", 0.1), ("A", 0.5), ("naive", 0.1), ("naive", 0.5)):
            for k in (1, 2):
                heat_small(method, k, rho, mode)
    if "loss_param" in todo:
        for method in ("naive", "A", "B"):
            loss_vs_param(method, mode)
    if "tuned" in todo:
        for vary in ("lam1", "lam2", "rho"):
            tuned(vary, mode)
