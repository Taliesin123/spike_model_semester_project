import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")     # half of the CPU: other computations can run at the same time
os.environ.setdefault("OMP_NUM_THREADS", "4")
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import source_twospike as sts       # theory
import source_plots as sp           # simulations
import source_style as ss           # style of the figures (report / presentation)
# Estimators of the naive method, method A (top eigvec of A_+, mu = mu_R^A > 0) and method B (A_-, mu = -mu_R^B < 0):
#   1D plots of m1, m2 vs lam1, lam2, rho (A and B)
#   heat maps of m1, m2 in the (lam1, rho) plane (naive, A, B)
#   "recovered signals" diagrams: red = m1, green = m2, yellow = both (naive in (a, b), A and B in (lam1, lam2))
# Simulations (and the slow theory grids) are cached in results_final/cache/ (npz).

DIR_PLOTS = "results_final"
DIR_CACHE = os.path.join(DIR_PLOTS, "cache")
os.makedirs(DIR_CACHE, exist_ok=True)
ALPHA = np.sqrt(0.5)
MU_A, MU_B = 0.5, -2.0                  # mu_R^A = 0.5, mu_R^B = 2
NAME = {"naive": "naive", "A": "method A", "B": "method B"}
PARAM = {"naive": "", "A": r", $\mu_R^A = 0.5$", "B": r", $\mu_R^B = 2$"}


def cached(name, x, compute):
    """compute() saved in DIR_CACHE/name.npz, reused if the grid x is the same."""
    cache = os.path.join(DIR_CACHE, f"{name}.npz")
    if os.path.exists(cache) and np.array_equal(np.load(cache)["x"], x):
        return np.load(cache)["out"]
    out = compute()
    np.savez(cache, x=x, out=out)
    return out


def theory_AB(lam1, lam2, rho):
    """[m1^A, m2^A, m1^B, m2^B] theory (A: sts.Apm_theory top spike, B: sts.overlap_B_theory)."""
    mA = sts.Apm_theory(lam1, lam2, rho, MU_A)[2][0, :2]
    mB = sts.overlap_B_theory(lam1, lam2, rho, MU_B, None)[:2]
    return np.array([mA[0], mA[1], mB[0], mB[1]])


# ---------------------------------------------------------------- 1D plots of m1, m2 (methods A and B)
LAM1, LAM2, RHO = 3.0, 2.0, 0.5         # report values
N_1D, REPS_1D = 1000, 10
VALUES = {"lam1": np.linspace(0.1, 4, 20), "lam2": np.linspace(0.1, 4, 20), "rho": np.linspace(0, 0.95, 20)}
LABEL = {"lam1": r"$\lambda_1$", "lam2": r"$\lambda_2$", "rho": r"$\rho$"}


def sims_1d(vary):
    """sp.overlaps_AB_sweep (same draws for A and B): (len(values), REPS_1D, 4)."""
    x = VALUES[vary]
    name = f"AB_vs_{vary}_lam1={LAM1}_lam2={LAM2}_rho={RHO}_muA={MU_A}_muB={MU_B}_n={N_1D}_M={REPS_1D}"
    return cached(name, x, lambda: sp.overlaps_AB_sweep(vary, x, N_1D, LAM1, LAM2, RHO, MU_A, MU_B, REPS_1D))


def bbp_1d(ax, method, vary, xt):
    """Vertical lines: lam1 = 1 (BBP of Y1, x_hat starts to carry x1), and theta_l = +-1 of the matrix
    (A: theta_1 = 1 of A_+, B: theta_1 = 1 (right outlier) and theta_2 = -1 (left outlier) of A_-)."""
    if vary == "lam1":
        ss.vline(ax, 1.0, label=r"BBP $\lambda_1 = 1$ ($\hat x_1$)", color="#888888", ls="--")
    mu = MU_A if method == "A" else MU_B
    theta = np.array([sts.Apm_theory(*[v if k == vary else d for k, d in (("lam1", LAM1), ("lam2", LAM2), ("rho", RHO))], mu)[0]
                      for v in xt])
    lines = [(0, 1, ":", ss.INK)] if method == "A" else [(0, 1, ":", ss.INK), (1, -1, "-.", ss.INK)]
    for l, sgn, ls, c in lines:
        k = np.where(np.diff(np.sign(theta[:, l] - sgn)) != 0)[0]
        for i, kk in enumerate(k):
            ss.vline(ax, xt[kk], label=rf"BBP $\theta_{l + 1} = {'+' if sgn > 0 else '-'}1$" if i == 0 else None, color=c, ls=ls)


def overlap_1d(method, vary, mode="report"):
    """m1, m2 of method A or B vs lam1, lam2 or rho: theory and simulations (mean +- std), BBP lines."""
    ss.set_style(mode)
    x, s = VALUES[vary], sims_1d(vary)
    off = 0 if method == "A" else 2
    xt = np.linspace(x[0], x[-1], 300)
    th = np.array([theory_AB(*[v if k == vary else d for k, d in (("lam1", LAM1), ("lam2", LAM2), ("rho", RHO))]) for v in xt])
    fig, ax = ss.figure(width=0.7, aspect=0.8)
    for k in range(2):
        c = ss.COLORS[k]
        ax.plot(xt, th[:, off + k], color=c, label=rf"theory $m_{k + 1}^{method}$")
        ax.errorbar(x, s[:, :, off + k].mean(1), yerr=s[:, :, off + k].std(1), color=c, marker=ss.MARKERS[k], ls="none",
                    label=rf"simulation $m_{k + 1}^{method}$")
    bbp_1d(ax, method, vary, xt)
    ax.set_xlabel(LABEL[vary])
    ax.set_ylabel("overlap")
    ax.set_ylim(-0.02, 1.02)
    p = {"lam1": rf"$\lambda_1 = {LAM1}$", "lam2": rf"$\lambda_2 = {LAM2}$", "rho": rf"$\rho = {RHO}$"}
    ax.set_title(NAME[method] + PARAM[method] + ", " + ", ".join(v for k, v in p.items() if k != vary))
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=2)
    ss.save(fig, f"method{method}_overlap_vs_{vary}_lam1={LAM1}_lam2={LAM2}_rho={RHO}_mu={MU_A if method == 'A' else MU_B}_{mode}", DIR_PLOTS)


# ---------------------------------------------------------------- heat maps of m1, m2 in the (lam1, rho) plane (as in the report)
LAM2_HEAT, N_HEAT, REPS_HEAT = 3.0, 500, 5
LAM1_HEAT = np.linspace(0.5, 4, 30)
RHO_HEAT = np.linspace(0, 1, 30)
LAM1_FINE = np.linspace(0.5, 4, 120)
RHO_FINE = np.linspace(0, 1, 120)
LEVELS = (0.2, 0.4, 0.6, 0.8, 0.95)


def sims_heat(method):
    """Simulated m1, m2 on LAM1_HEAT x RHO_HEAT: (len(rho), len(lam1), 2)."""
    x = np.concatenate([LAM1_HEAT, RHO_HEAT])
    if method == "naive":
        name = f"heat_naive_lam2={LAM2_HEAT}_n={N_HEAT}_M={REPS_HEAT}"
        return cached(name, x, lambda: np.stack(sp.overlap_naive_grid(LAM1_HEAT, RHO_HEAT, LAM2_HEAT, N_HEAT, REPS_HEAT, ALPHA), axis=-1))
    name = f"heat_AB_lam2={LAM2_HEAT}_muA={MU_A}_muB={MU_B}_n={N_HEAT}_M={REPS_HEAT}"
    Z = cached(name, x, lambda: sp.overlaps_AB_grid(LAM1_HEAT, RHO_HEAT, "rho", LAM2_HEAT, None, MU_A, MU_B, N_HEAT, REPS_HEAT))
    return Z[..., :2] if method == "A" else Z[..., 2:]


def theory_heat(method):
    """Theory m1, m2 on LAM1_FINE x RHO_FINE: (len(rho), len(lam1), 2) (cached, overlap_B_theory is slow)."""
    def compute():
        T = np.zeros((len(RHO_FINE), len(LAM1_FINE), 2))
        for i, rho in enumerate(RHO_FINE):
            for j, lam1 in enumerate(LAM1_FINE):
                if method == "naive":
                    T[i, j] = sts.overlap_naive_theory_report(lam1, LAM2_HEAT, rho, alpha=ALPHA)
                elif method == "A":
                    T[i, j] = sts.Apm_theory(lam1, LAM2_HEAT, rho, MU_A)[2][0, :2]
                else:
                    T[i, j] = sts.overlap_B_theory(lam1, LAM2_HEAT, rho, MU_B, None)[:2]
        return T
    x = np.concatenate([LAM1_FINE, RHO_FINE])
    mu = {"naive": "", "A": f"_mu={MU_A}", "B": f"_mu={MU_B}"}[method]
    return cached(f"theory_heat_{method}_lam2={LAM2_HEAT}{mu}", x, compute)


def heat(method, k, mode="report"):
    """Heat map of the simulated m_k (grey) in the (lam1, rho) plane, red: level lines of the theory."""
    ss.set_style(mode)
    Z, T = sims_heat(method)[..., k - 1], theory_heat(method)[..., k - 1]
    fig, ax = ss.figure(width=0.7, aspect=0.85)
    im = ax.pcolormesh(LAM1_HEAT, RHO_HEAT, Z, cmap="Greys", vmin=0, vmax=1, shading="nearest")
    fig.colorbar(im, ax=ax, label=rf"$m_{k}$ (simulation)")
    cs = ax.contour(LAM1_FINE, RHO_FINE, T, levels=list(LEVELS), colors=ss.COLORS[5], linewidths=1.0)
    ax.clabel(cs, fontsize=7)
    ax.plot([], [], color=ss.COLORS[5], lw=1.0, label=rf"theory $m_{k}$")
    ax.grid(False)
    ax.set_xlabel(r"$\lambda_1$")
    ax.set_ylabel(r"$\rho$")
    ax.set_title(NAME[method] + PARAM[method] + rf", $\lambda_2 = {LAM2_HEAT}$")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center")
    mu = {"naive": "", "A": f"_mu={MU_A}", "B": f"_mu={MU_B}"}[method]
    ss.save(fig, f"heat_{method}_m{k}_lam2={LAM2_HEAT}{mu}_n={N_HEAT}_{mode}", DIR_PLOTS)


# ---------------------------------------------------------------- "recovered signals" diagrams (as in the report)
RHO_PHASE, N_PHASE, REPS_PHASE, OMAX = 0.3, 500, 3, 0.7
GRID = np.linspace(0.1, 3, 50)


def sims_phase(method):
    """Simulated m1, m2 on GRID x GRID (naive: (a, b), A and B: (lam1, lam2)): (len(y), len(x), 2)."""
    if method == "naive":
        name = f"phase_naive_rho={RHO_PHASE}_n={N_PHASE}_M={REPS_PHASE}"
        return cached(name, GRID, lambda: sp.naive_ab_grid(GRID, GRID, RHO_PHASE, N_PHASE, REPS_PHASE, ALPHA))
    name = f"phase_AB_rho={RHO_PHASE}_muA={MU_A}_muB={MU_B}_n={N_PHASE}_M={REPS_PHASE}"
    Z = cached(name, GRID, lambda: sp.overlaps_AB_grid(GRID, GRID, "lam2", None, RHO_PHASE, MU_A, MU_B, N_PHASE, REPS_PHASE))
    return Z[..., :2] if method == "A" else Z[..., 2:]


def phase(method, mode="report"):
    """Colour = (red, green) = (m1, m2) / OMAX: black = none, red = x1 only, green = x2 only, yellow = both.
    Theory: naive -> theta_+ = 1 and a = 1, b = 1; A -> f_01 (A_+ top eigenvalue leaves the bulk); B -> none."""
    ss.set_style(mode)
    Z = sims_phase(method)
    rgb = np.zeros((*Z.shape[:2], 3))
    rgb[..., :2] = np.clip(Z / OMAX, 0, 1)
    fig, ax = ss.figure(width=0.7, aspect=1.0)
    d = (GRID[1] - GRID[0]) / 2
    ax.imshow(rgb, origin="lower", extent=[GRID[0] - d, GRID[-1] + d, GRID[0] - d, GRID[-1] + d], aspect="auto")
    handles = [mpatches.Patch(facecolor="k", edgecolor="#999999", label="none"),
               mpatches.Patch(facecolor="r", edgecolor="#999999", label=r"$x_1$ only"),
               mpatches.Patch(facecolor=(0, 1, 0), edgecolor="#999999", label=r"$x_2$ only"),
               mpatches.Patch(facecolor="y", edgecolor="#999999", label="both")]
    fine = np.linspace(GRID[0], GRID[-1], 400)
    if method == "naive":
        Xa, Xb = np.meshgrid(fine, fine)
        ax.contour(Xa, Xb, sts.eigval_P(Xa, Xb, RHO_PHASE)[0], levels=[1], colors="white", linewidths=1.2)
        handles.append(plt.Line2D([], [], color="white", label=r"$\theta_+ = 1$"))
        ax.axvline(1, color="white", ls="--", lw=0.8)
        ax.axhline(1, color="white", ls="--", lw=0.8)
        handles.append(plt.Line2D([], [], color="white", ls="--", label=r"$a = 1$, $b = 1$"))
        xlab, ylab = r"$a$", r"$b$"
    else:
        if method == "A":
            ax.plot(fine, [sts.f_01(l, RHO_PHASE, MU_A, None) for l in fine], color="white", lw=1.2)
            handles.append(plt.Line2D([], [], color="white", label=r"theory $f_{0\to 1}$"))
        xlab, ylab = r"$\lambda_1$", r"$\lambda_2$"
    ax.set_xlim(GRID[0], GRID[-1])
    ax.set_ylim(GRID[0], GRID[-1])
    ax.grid(False)
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)
    ax.set_title(NAME[method] + PARAM[method] + rf", $\rho = {RHO_PHASE}$, threshold {OMAX}")
    leg = fig.legend(handles=handles, loc="outside lower center", ncol=3)
    leg.get_frame().set_facecolor("#bbbbbb")          # white lines visible in the legend
    mu = {"naive": "", "A": f"_mu={MU_A}", "B": f"_mu={MU_B}"}[method]
    ss.save(fig, f"recovery_{method}_rho={RHO_PHASE}{mu}_n={N_PHASE}_{mode}", DIR_PLOTS)


if __name__ == "__main__":
    # python plot_maker_methods.py              -> 1D plots, heat maps, recovery diagrams (report style)
    # python plot_maker_methods.py heat slides  -> only the heat maps, presentation style
    args = sys.argv[1:]
    mode = "presentation" if "slides" in args else "report"
    todo = [a for a in args if a != "slides"] or ["1d", "heat", "phase"]
    if "1d" in todo:
        for method in ("A", "B"):
            for vary in ("lam1", "lam2", "rho"):
                overlap_1d(method, vary, mode)
    if "heat" in todo:
        for method in ("naive", "A", "B"):
            for k in (1, 2):
                heat(method, k, mode)
    if "phase" in todo:
        for method in ("naive", "A", "B"):
            phase(method, mode)
