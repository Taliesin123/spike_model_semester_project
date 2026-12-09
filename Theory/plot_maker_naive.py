import sys
import os
import numpy as np
import matplotlib.pyplot as plt
import source_twospike as sts       # theory
import source_plots as sp           # simulations
import source_style as ss           # style of the figures (report / presentation)
# Naive method: Y_naive = alpha Y1 + sqrt(1 - alpha^2) Y2, a = alpha lam1, b = sqrt(1 - alpha^2) lam2.
# Simulations are cached in results/cache/ (npz): delete the file (or change n, reps, values) to redo them.

DIR_PLOTS = "results_final"
DIR_CACHE = os.path.join(DIR_PLOTS, "cache")
os.makedirs(DIR_CACHE, exist_ok=True)

A, B, RHO = 0.8, 0.8, 0.5                      # a, b < 1 so that the BBP transition theta_+ = 1 is visible
N, REPS = 1000, 10
VALUES = {"a": np.linspace(0.1, 4, 20), "b": np.linspace(0.1, 4, 20), "rho": np.linspace(0, 0.95, 20)}
LABEL = {"a": r"$a$", "b": r"$b$", "rho": r"$\rho$"}


def sims(vary):
    """sp.naive_sweep, cached: array (len(values), REPS, 4) = [eig_1, eig_2, |<v,x1>|, |<v,x2>|]."""
    values = VALUES[vary]
    cache = os.path.join(DIR_CACHE, f"naive_vs_{vary}_a={A}_b={B}_rho={RHO}_n={N}_M={REPS}.npz")
    if os.path.exists(cache) and np.array_equal(np.load(cache)["x"], values):
        return np.load(cache)["sims"]
    out = sp.naive_sweep(vary, values, N, A, B, RHO, REPS)
    np.savez(cache, x=values, sims=out)
    return out


def theory(vary, x):
    """theta_+, theta_- (eigval_P), outliers theta + 1/theta or 2 (eigval_Y), m1, m2 (overlap_naive_signal), on the grid x."""
    th = np.zeros((len(x), 6))
    for j, v in enumerate(x):
        p = dict(a=A, b=B, rho=RHO)
        p[vary] = v
        tp, tm = sts.eigval_P(p["a"], p["b"], p["rho"])
        e1, e2 = sts.eigval_Y(p["a"], p["b"], p["rho"])
        m1, m2 = sts.overlap_naive_signal(tp, p["rho"], p["a"], p["b"])
        th[j] = [tp, tm, e1, e2, m1, m2]
    return th


def bbp(ax, x, theta):
    """Vertical line where theta crosses 1 (BBP transition), if it does in the range."""
    k = np.where(np.diff(np.sign(theta - 1)) != 0)[0]
    for i, kk in enumerate(k):
        ss.vline(ax, x[kk], label=r"BBP $\theta_+ = 1$" if i == 0 else None, color="#888888", ls=":")


def fixed(vary):
    """Title with the fixed parameters."""
    p = {"a": rf"$a = {A}$", "b": rf"$b = {B}$", "rho": rf"$\rho = {RHO}$"}
    return ", ".join(v for k, v in p.items() if k != vary)


def eig_vs(vary, mode="report"):
    """2 largest eigenvalues of Y_naive: theory theta + 1/theta (or 2) and simulations (mean +- std)."""
    ss.set_style(mode)
    x, s = VALUES[vary], sims(vary)
    xt = np.linspace(x[0], x[-1], 400)
    th = theory(vary, xt)
    fig, ax = ss.figure(width=0.7, aspect=0.8)
    for k, name in enumerate(["+", "-"]):
        c = ss.COLORS[k]
        ax.plot(xt, th[:, 2 + k], color=c, label=rf"theory $\theta_{{{name}}} + 1/\theta_{{{name}}}$ (or 2)")
        ax.errorbar(x, s[:, :, k].mean(1), yerr=s[:, :, k].std(1), color=c, marker=ss.MARKERS[k], ls="none",
                    label=f"simulation, eigenvalue {k + 1}")
    ax.set_xlabel(LABEL[vary])
    bbp(ax, xt, th[:, 0])
    ax.axhline(2, color="#888888", ls="--", lw=0.8, label="bulk edge $2$", zorder=1)
    ax.set_ylabel("eigenvalue")
    ax.set_title(fixed(vary))
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=2)
    ss.save(fig, f"naive_eig_vs_{vary}_a={A}_b={B}_rho={RHO}_{mode}", DIR_PLOTS)


def overlap_vs(vary, mode="report"):
    """Overlaps m1 = |<v,x1>|, m2 = |<v,x2>| of the top eigenvector of Y_naive: theory and simulations, BBP theta_+ = 1."""
    ss.set_style(mode)
    x, s = VALUES[vary], sims(vary)
    xt = np.linspace(x[0], x[-1], 400)
    th = theory(vary, xt)
    fig, ax = ss.figure(width=0.7, aspect=0.8)
    for k in range(2):
        c = ss.COLORS[k]
        ax.plot(xt, th[:, 4 + k], color=c, label=rf"theory $m_{k + 1}$")
        ax.errorbar(x, s[:, :, 2 + k].mean(1), yerr=s[:, :, 2 + k].std(1), color=c, marker=ss.MARKERS[k], ls="none",
                    label=rf"simulation $m_{k + 1}$")
    bbp(ax, xt, th[:, 0])
    ax.set_xlabel(LABEL[vary])
    ax.set_ylabel("overlap")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title(fixed(vary))
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=2)
    ss.save(fig, f"naive_overlap_vs_{vary}_a={A}_b={B}_rho={RHO}_{mode}", DIR_PLOTS)


if __name__ == "__main__":
    # python plot_maker_naive.py            -> all plots, report style
    # python plot_maker_naive.py eig slides -> only eigenvalue plots, presentation style
    args = sys.argv[1:]
    mode = "presentation" if "slides" in args else "report"
    todo = [a for a in args if a != "slides"] or ["eig", "overlap"]
    for vary in ("a", "b", "rho"):
        if "eig" in todo: eig_vs(vary, mode)
        if "overlap" in todo: overlap_vs(vary, mode)
