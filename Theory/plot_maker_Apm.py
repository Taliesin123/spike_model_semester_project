import sys
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
import source_twospike as sts       # theory
import source_plots as sp           # simulations
import source_style as ss           # style of the figures (report / presentation)
# Matrices A_+ = Y2 + 2 mu_R^A F1(x_hat) (mu > 0) and A_- = Y2 - 2 mu_R^B F1(x_hat) (mu < 0), x_hat = top eigvec of Y1.
# Spikes theta_l of B (sts.Apm_theory): A_+ -> theta_1 >= theta_2 >= theta_3 = 0, A_- -> theta_1 > 0 > theta_2, theta_3 = 0.
# Simulations are cached in results/cache/ (npz): delete the file (or change n, reps, values) to redo them.

DIR_PLOTS = "results_final"
DIR_CACHE = os.path.join(DIR_PLOTS, "cache")
os.makedirs(DIR_CACHE, exist_ok=True)

LAM1 = {"Aplus": 3.0, "Aminus": 2.0}          # A_-: lam1 = 2 (lam1 = 3 puts the left outlier at -15.7, the rest is invisible)
LAM2, RHO = 2.0, 0.5                           # report values
MUS = {"Aplus": 0.5, "Aminus": -2.0}           # mu_R^A = 0.5 (A_+), mu_R^B = 2 (A_-)
NAME = {"Aplus": r"$A_+$", "Aminus": r"$A_-$"}
MU_LABEL = {"Aplus": r"$\mu_R^A = 0.5$", "Aminus": r"$\mu_R^B = 2$"}
N, REPS = 1000, 10
VALUES = {"lam2": np.linspace(0.1, 4, 20), "rho": np.linspace(0, 0.95, 20)}
LAM1_VALUES = {"Aplus": np.linspace(0.1, 4, 20), "Aminus": np.linspace(0.1, 2.5, 20)}
LABEL = {"lam1": r"$\lambda_1$", "lam2": r"$\lambda_2$", "rho": r"$\rho$"}
N_PHASE, REPS_PHASE, NGRID, TOL = 500, 3, 25, 0.05     # TOL: outlier = eigenvalue beyond 2 + TOL (finite-n shift of the boundaries)


def values(mat, vary):
    return LAM1_VALUES[mat] if vary == "lam1" else VALUES[vary]


def sims(mat, vary):
    """sp.Apm_sweep for one matrix, cached: array (len(values), REPS, 3, 4)
    [..., l, 0] = eigenvalue of u_l, [..., l, i] = |<u_l, x_i>|."""
    x, mu = values(mat, vary), MUS[mat]
    cache = os.path.join(DIR_CACHE, f"{mat}_vs_{vary}_lam1={LAM1[mat]}_lam2={LAM2}_rho={RHO}_mu={mu}_n={N}_M={REPS}.npz")
    if os.path.exists(cache) and np.array_equal(np.load(cache)["x"], x):
        return np.load(cache)["sims"]
    out = sp.Apm_sweep(vary, x, N, LAM1[mat], LAM2, RHO, [mu], REPS)[:, :, 0]
    np.savez(cache, x=x, sims=out)
    return out


def theory(mat, vary, x):
    """sts.Apm_theory on the grid x: theta (len(x), 3), eig (len(x), 3), ov (len(x), 3, 3)."""
    theta, eig, ov = np.zeros((len(x), 3)), np.zeros((len(x), 3)), np.zeros((len(x), 3, 3))
    for j, v in enumerate(x):
        p = dict(lam1=LAM1[mat], lam2=LAM2, rho=RHO)
        p[vary] = v
        theta[j], eig[j], ov[j] = sts.Apm_theory(p["lam1"], p["lam2"], p["rho"], MUS[mat])
    return theta, eig, ov


def bbp(ax, x, theta):
    """Vertical lines where theta_l crosses +1 (dotted) or -1 (dash-dot) (BBP transition of u_l), l = 1, 2, color of u_l."""
    for l in range(2):
        for sgn, ls in ((1, ":"), (-1, "-.")):
            k = np.where(np.diff(np.sign(theta[:, l] - sgn)) != 0)[0]
            for i, kk in enumerate(k):
                ss.vline(ax, x[kk], label=rf"BBP $\theta_{l + 1} = {'+' if sgn > 0 else '-'}1$" if i == 0 else None,
                         color=ss.COLORS[l], ls=ls)


def title(mat, vary):
    p = {"lam1": rf"$\lambda_1 = {LAM1[mat]}$", "lam2": rf"$\lambda_2 = {LAM2}$", "rho": rf"$\rho = {RHO}$"}
    return f"{NAME[mat]}, {MU_LABEL[mat]}, " + ", ".join(v for k, v in p.items() if k != vary)


def eig_vs(mat, vary, mode="report"):
    """Eigenvalues of u_1, u_2, u_3: theory theta_l + 1/theta_l (or bulk edge +-2) and simulations (mean +- std)."""
    ss.set_style(mode)
    x, s = values(mat, vary), sims(mat, vary)
    xt = np.linspace(x[0], x[-1], 400)
    theta, eig, _ = theory(mat, vary, xt)
    fig, ax = ss.figure(width=0.7, aspect=0.8)
    for l in range(3):
        c = ss.COLORS[l]
        ax.plot(xt, eig[:, l], color=c, label=rf"theory $\theta_{l + 1} + 1/\theta_{l + 1}$ (or $\pm 2$)")
        ax.errorbar(x, s[:, :, l, 0].mean(1), yerr=s[:, :, l, 0].std(1), color=c, marker=ss.MARKERS[l], ls="none",
                    label=rf"simulation $u_{l + 1}$")
    ax.set_xlabel(LABEL[vary])
    bbp(ax, xt, theta)
    for e in ((2, -2) if MUS[mat] < 0 else (2,)):        # bulk edges (only +2 visible for A_+)
        ax.axhline(e, color="#888888", ls="--", lw=0.8, label=r"bulk edge $\pm 2$" if e == 2 else None, zorder=1)
    ax.set_ylabel("eigenvalue")
    ax.set_title(title(mat, vary))
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=2)
    ss.save(fig, f"{mat}_eig_vs_{vary}_lam1={LAM1[mat]}_lam2={LAM2}_rho={RHO}_mu={MUS[mat]}_{mode}", DIR_PLOTS)


def overlap_vs(mat, vary, i, mode="report"):
    """Overlaps |<u_l, x_i>|, l = 1, 2, 3, for one x_i (i = 1, 2, 3): theory and simulations, BBP theta_l = +-1."""
    ss.set_style(mode)
    x, s = values(mat, vary), sims(mat, vary)
    xt = np.linspace(x[0], x[-1], 400)
    theta, _, ov = theory(mat, vary, xt)
    fig, ax = ss.figure(width=0.7, aspect=0.8)
    for l in range(3):
        c = ss.COLORS[l]
        ax.plot(xt, ov[:, l, i - 1], color=c, label=rf"theory $|\langle u_{l + 1}, x_{i} \rangle|$")
        ax.errorbar(x, s[:, :, l, i].mean(1), yerr=s[:, :, l, i].std(1), color=c, marker=ss.MARKERS[l], ls="none",
                    label=rf"simulation $|\langle u_{l + 1}, x_{i} \rangle|$")
    bbp(ax, xt, theta)
    ax.set_xlabel(LABEL[vary])
    ax.set_ylabel(rf"overlap with $x_{i}$")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title(title(mat, vary))
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=2)
    ss.save(fig, f"{mat}_overlap_x{i}_vs_{vary}_lam1={LAM1[mat]}_lam2={LAM2}_rho={RHO}_mu={MUS[mat]}_{mode}", DIR_PLOTS)


# ---------------------------------------------------------------- phase diagrams in the (lam1, lam2) plane
LAM_GRID = np.linspace(0.1, 4, NGRID)


def sims_phase():
    """sp.Apm_outliers_grid for A_+ and A_- (same draws), cached: (2, 2, NGRID, NGRID) = [k, right/left, lam2, lam1]."""
    mus = list(MUS.values())
    cache = os.path.join(DIR_CACHE, f"Apm_phase_rho={RHO}_mu={mus}_n={N_PHASE}_M={REPS_PHASE}_grid={NGRID}_tol={TOL}.npz")
    if os.path.exists(cache) and np.array_equal(np.load(cache)["x"], LAM_GRID):
        return np.load(cache)["sims"]
    out = sp.Apm_outliers_grid(LAM_GRID, LAM_GRID, RHO, mus, N_PHASE, REPS_PHASE, TOL)
    np.savez(cache, x=LAM_GRID, sims=out)
    return out


def _heatmap(ax, Z, colors, labels):
    """Discrete heat map of the phases Z (integers 0..len(colors)-1) on the LAM_GRID x LAM_GRID grid."""
    d = (LAM_GRID[1] - LAM_GRID[0]) / 2
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(len(colors) + 1) - 0.5, len(colors))
    ax.imshow(Z, origin="lower", cmap=cmap, norm=norm, aspect="auto",
              extent=[LAM_GRID[0] - d, LAM_GRID[-1] + d, LAM_GRID[0] - d, LAM_GRID[-1] + d])
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=c, edgecolor="#999999", lw=0.5, label=lab) for c, lab in zip(colors, labels)]
    ax.grid(False)
    return handles


def phase_Aplus(mode="report"):
    """A_+: number of outliers (simulation, rounded mean) + theory boundaries f_01 and f_12."""
    ss.set_style(mode)
    mu = MUS["Aplus"]
    Z = np.rint(sims_phase()[0, 0])
    fig, ax = ss.figure(width=0.7, aspect=1.0)
    handles = _heatmap(ax, Z, ["#ffffff", "#7fb0ea", "#1f5fae"], ["0 outlier", "1 outlier", "2 outliers"])
    l1 = np.linspace(LAM_GRID[0], LAM_GRID[-1], 800)
    f01 = np.array([sts.f_01(l, RHO, mu, None) for l in l1])
    f12 = np.array([sts.f_12(l, RHO, mu, None) for l in l1])
    handles += ax.plot(l1, f01, color=ss.REF, ls="-", label=r"theory $f_{0\to 1}$")
    handles += ax.plot(l1, f12, color=ss.REF, ls="--", label=r"theory $f_{1\to 2}$")
    ax.set_xlim(LAM_GRID[0], LAM_GRID[-1])
    ax.set_ylim(LAM_GRID[0], LAM_GRID[-1])
    ax.set_xlabel(r"$\lambda_1$")
    ax.set_ylabel(r"$\lambda_2$")
    ax.set_title(rf"{NAME['Aplus']}, {MU_LABEL['Aplus']}, $\rho = {RHO}$")
    fig.legend(handles=handles, loc="outside lower center", ncol=3)
    ss.save(fig, f"Aplus_phase_rho={RHO}_mu={mu}_{mode}", DIR_PLOTS)


def phase_Aminus(mode="report"):
    """A_-: right / left outliers (simulation, rounded means) + theory boundaries f_R, f_L and Lam (1 - m1^2 rho^2) = -1."""
    ss.set_style(mode)
    mu = MUS["Aminus"]
    R, L = np.rint(sims_phase()[1])
    Z = np.minimum(R, 1) + 2 * np.minimum(L, 1)
    fig, ax = ss.figure(width=0.7, aspect=1.0)
    handles = _heatmap(ax, Z, ["#ffffff", "#9a7fd1", "#f29a6e", "#1f5fae"],
                       ["no outlier", "right outlier", "left outlier", "right + left"])
    l1 = np.linspace(LAM_GRID[0], LAM_GRID[-1], 800)
    fR = np.array([sts.f_R(l, RHO, mu, None) for l in l1])
    fL = np.array([sts.f_L(l, RHO, mu, None) for l in l1])
    handles += ax.plot(l1, fR, color=ss.REF, ls="-", label=r"theory $f_R$")
    handles += ax.plot(l1, fL, color=ss.REF, ls="--", label=r"theory $f_L$")
    g = np.array([sts.Lambda_theory(l, mu, None) * (1 - sts.m1_theory(l) ** 2 * RHO ** 2) + 1 for l in l1])
    for i, kk in enumerate(np.where(np.diff(np.sign(g)) != 0)[0]):
        line = ax.axvline(l1[kk], color=ss.REF, ls=":", lw=0.8,
                          label=r"$\Lambda(1 - m_1^2\rho^2) = -1$" if i == 0 else None)
        if i == 0:
            handles.append(line)
    ax.set_xlim(LAM_GRID[0], LAM_GRID[-1])
    ax.set_ylim(LAM_GRID[0], LAM_GRID[-1])
    ax.set_xlabel(r"$\lambda_1$")
    ax.set_ylabel(r"$\lambda_2$")
    ax.set_title(rf"{NAME['Aminus']}, {MU_LABEL['Aminus']}, $\rho = {RHO}$")
    fig.legend(handles=handles, loc="outside lower center", ncol=3)
    ss.save(fig, f"Aminus_phase_rho={RHO}_mu={mu}_{mode}", DIR_PLOTS)


if __name__ == "__main__":
    # python plot_maker_Apm.py                  -> all plots, report style
    # python plot_maker_Apm.py phase            -> only the phase diagrams
    # python plot_maker_Apm.py eig overlap slides
    args = sys.argv[1:]
    mode = "presentation" if "slides" in args else "report"
    todo = [a for a in args if a != "slides"] or ["eig", "overlap", "phase"]
    for mat in MUS:
        for vary in ("lam1", "lam2", "rho"):
            if "eig" in todo: eig_vs(mat, vary, mode)
            if "overlap" in todo:
                for i in (1, 2, 3):
                    overlap_vs(mat, vary, i, mode)
    if "phase" in todo:
        phase_Aplus(mode)
        phase_Aminus(mode)
