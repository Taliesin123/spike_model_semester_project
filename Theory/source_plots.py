import numpy as np
import matplotlib.pyplot as plt
from class_twospike import TwoSpikes, cv_mu, mu_equilibrium
import source_twospike as sts
import class_twospike
from class_twospike import solve_norm_constrained
from scipy.optimize import brentq

# solve_norm_constrained calls brentq, but class_twospike.py never imports it (NameError).
# We do not touch class_twospike.py: we just give the module brentq from here.
class_twospike.brentq = brentq
# Functions used while plotting (simulations, sweeps), so that the plot_maker files stay lean.
# Theory formulas are in source_twospike.py, the class and the method solvers in class_twospike.py.


# ---------------------------------------------------------------- naive estimator (top eigvec of Y)
# used by fig_eig, fig_lambda, heat, fig_phase in plot_maker_tali.py

def make(n, a, b, rho, alpha=np.sqrt(0.5)):
    """TwoSpikes instance parametrised by a = alpha lam1 and b = sqrt(1 - alpha^2) lam2 (the weights in P)."""
    return TwoSpikes(n, a / alpha, b / np.sqrt(1 - alpha**2), rho, alpha=alpha)


def top2(Y):
    w, V = np.linalg.eigh(Y)
    return w[-1:-3:-1], V[:, -1:-3:-1]        # 2 largest, descending


def sample_overlaps(n, a, b, rho, reps, alpha=np.sqrt(0.5)):
    """Mean over reps of (|<x_hat,x1>|, |<x_hat,x2>|), x_hat = top eigenvector of Y = naive_matrix."""
    o = np.zeros(2)
    for _ in range(reps):
        S = make(n, a, b, rho, alpha)
        S.compute_naive()                    # x_hat = top eigenvector of Y = alpha Y1 + sqrt(1-alpha^2) Y2
        o += S.overlaps("naive")
    return o / reps



# ---------------------------------------------------------------- comparison of the methods A, B, naive

def comparison1D(vary_param, values, N, lambda1, lambda2, rho, mu,
                 M=20, method=("A", "B"), optimal_mu=False):
    """Sweep one parameter and measure the recovery quality of each method.

    Parameters
    ----------
    vary_param : str
        Which parameter to sweep: one of {"N", "lambda1", "lambda2",
        "rho", "mu"}.
    values : iterable
        Values taken by ``vary_param``.
    N, lambda1, lambda2, rho, mu : floats
        Default model parameters (the swept one is overwritten).
    M : int
        Number of independent resamples per point (for averaging).
    method : sequence of str
        Subset of {"A", "B", "naive"} to evaluate.
    optimal_mu : bool
        When sweeping something other than mu, if True cross-validate mu at
        each point; otherwise use the equilibrium value mu_eq.

    Returns
    -------
    dict with keys "values" and, per method m, the arrays
        f"{m}_overlap1", f"{m}_overlap1_std",
        f"{m}_overlap2", f"{m}_overlap2_std",
        f"{m}_sum",      f"{m}_sum_std".
    """
    method = list(method)
    out = {"values": np.asarray(values, dtype=float)}
    acc = {m: {"o1": [], "o1s": [], "o2": [], "o2s": [], "s": [], "ss": []}
           for m in method}

    for value in values:
        params = {"N": N, "lambda1": lambda1, "lambda2": lambda2,
                  "rho": rho, "mu": mu}
        params[vary_param] = value

        # choose mu when it is not the swept parameter
        if vary_param != "mu":
            mu_eq = mu_equilibrium(params["lambda1"], params["lambda2"])
            if optimal_mu:
                MU = np.linspace(mu_eq - mu_eq / 10, mu_eq + mu_eq / 10, 15)
                params["mu"], _, _ = cv_mu(
                    MU, int(params["N"]), params["rho"],
                    params["lambda1"], params["lambda2"], M=M, method="A")
            else:
                params["mu"] = mu_eq

        runs = {m: {"o1": [], "o2": []} for m in method}
        for _ in range(M):
            S = TwoSpikes(int(params["N"]), params["lambda1"],
                          params["lambda2"], params["rho"], params["mu"])
            S.compute_method(method)
            for m in method:
                o1, o2 = S.overlaps(m)
                runs[m]["o1"].append(o1)
                runs[m]["o2"].append(o2)

        for m in method:
            o1 = np.array(runs[m]["o1"])
            o2 = np.array(runs[m]["o2"])
            s = 0.5 * (o1 + o2)
            acc[m]["o1"].append(o1.mean())
            acc[m]["o1s"].append(o1.std() / np.sqrt(M))
            acc[m]["o2"].append(o2.mean())
            acc[m]["o2s"].append(o2.std() / np.sqrt(M))
            acc[m]["s"].append(s.mean())
            acc[m]["ss"].append(s.std() / np.sqrt(M))

    for m in method:
        out[f"{m}_overlap1"] = np.array(acc[m]["o1"])
        out[f"{m}_overlap1_std"] = np.array(acc[m]["o1s"])
        out[f"{m}_overlap2"] = np.array(acc[m]["o2"])
        out[f"{m}_overlap2_std"] = np.array(acc[m]["o2s"])
        out[f"{m}_sum"] = np.array(acc[m]["s"])
        out[f"{m}_sum_std"] = np.array(acc[m]["ss"])

    return out


def comparison2D(vary_param1, values1, vary_param2, values2,
                  N, lambda1, lambda2, rho, mu,
                  M=20, method=("A", "B"), optimal_mu=False):
    """Sweep two parameters and measure the recovery quality of each method.
    Returns
    -------
    dict avec "values1", "values2" (1D), et par méthode m les tableaux 2D
    (shape (len(values1), len(values2))) :
        f"{m}_overlap1", f"{m}_overlap2"
    (moyennes sur M tirages, pas de std).
    """
    if isinstance(method, str):
        method = [method]
    else:
        method = list(method)

    values1 = np.asarray(values1, dtype=float)
    values2 = np.asarray(values2, dtype=float)

    out = {"values1": values1, "values2": values2}

    shape = (len(values1), len(values2))
    grids = {m: {"o1": np.zeros(shape), "o2": np.zeros(shape)} for m in method}

    for i, v1 in enumerate(values1):
        for j, v2 in enumerate(values2):
            params = {"N": N, "lambda1": lambda1, "lambda2": lambda2,
                      "rho": rho, "mu": mu}
            params[vary_param1] = v1
            params[vary_param2] = v2

            # choix de mu s'il n'est balayé sur aucun des deux axes
            if vary_param1 != "mu" and vary_param2 != "mu":
                mu_eq = mu_equilibrium(params["lambda1"], params["lambda2"])
                if optimal_mu:
                    MU = np.linspace(mu_eq - mu_eq / 10, mu_eq + mu_eq / 10, 15)
                    params["mu"], _, _ = cv_mu(
                        MU, int(params["N"]), params["rho"],
                        params["lambda1"], params["lambda2"], M=M, method="A")
                else:
                    params["mu"] = mu_eq

            runs = {m: {"o1": [], "o2": []} for m in method}
            for _ in range(M):
                S = TwoSpikes(int(params["N"]), params["lambda1"],
                              params["lambda2"], params["rho"], params["mu"])
                S.compute_method(method)
                for m in method:
                    o1, o2 = S.overlaps(m)
                    runs[m]["o1"].append(o1)
                    runs[m]["o2"].append(o2)

            for m in method:
                grids[m]["o1"][i, j] = np.mean(runs[m]["o1"])
                grids[m]["o2"][i, j] = np.mean(runs[m]["o2"])

    for m in method:
        out[f"{m}_overlap1"] = grids[m]["o1"]
        out[f"{m}_overlap2"] = grids[m]["o2"]

    return out


def plot_comparison2D(result, vary_param1, vary_param2, method=("A", "B"),
                       functions=None, cmap="viridis", vmin=0, vmax=1,
                       figsize=(11, 4.5)):
    """Plot the colormaps produced by comparison2D.

    Parameters
    functions : list of (callable, str, dict) or None
        prend [f, label, kwargs]
            f: array de valeurs de param1 ou fonction de param1
            param2 = f(param1) 
            kwargs: ex: {"color": "k"} 
        -> plot la fonction sur la fig 2D
    """
    values1 = result["values1"]
    values2 = result["values2"]
    figs = {}
    if isinstance(method, str):
        method = [method]
    else:
        method = list(method)
        
    for m in method:
        fig, axes = plt.subplots(1, 2, figsize=figsize, constrained_layout=True)
        for ax, key, title in zip(axes,
                                   [f"{m}_overlap1", f"{m}_overlap2"],
                                   ["overlap 1", "overlap 2"]):
            Z = result[key]  # shape (len(values1), len(values2))
            pc = ax.pcolormesh(values2, values1, Z, shading="auto",
                                cmap=cmap, vmin=vmin, vmax=vmax)
            fig.colorbar(pc, ax=ax, label=title)
            ax.set_xlabel(vary_param2)
            ax.set_ylabel(vary_param1)
            ax.set_title(f"Method {m} — {title}")
            ax.set_ylim(values1[0],values1[-1])

            if functions is not None:
                for item in functions:
                    f_or_x, y_or_label, *rest = item
                    if callable(f_or_x):
                        label = rest[0] if rest else ""
                        kwargs = rest[1] if len(rest) > 1 else {}
                        x_plot = values1
                        y_plot = f_or_x(values1)
                    else:
                        # f_or_x = x_array (param2), y_or_label = y_array (param1)
                        x_plot = f_or_x
                        y_plot = y_or_label
                        label = rest[0] if rest else ""
                        kwargs = rest[1] if len(rest) > 1 else {}
                    kwargs = dict(kwargs) if kwargs else {}
                    kwargs.setdefault("color", "white")
                    kwargs.setdefault("lw", 2)
                    ax.plot(x_plot, y_plot, label=label, **kwargs)
                ax.legend(loc="best", fontsize=8)

        fig.suptitle(f"Method {m}")
        figs[m] = fig

    return figs



# ---------------------------------------------------------------- the three choices of x in A = Y2 - I + 2 mu F1(x)
# overlaps_A_one_draw: used by overlap_x1_vs_n, overlap_x1_vs_rho, overlap_x1_vs_lam1 in plot_maker_tali.py
# overlaps_xhat_one_draw: used by overlap_xhat_vs_n, overlap_xhat_vs_rho, overlap_xhat_vs_lam1 in plot_maker_tali.py
# top_eig_A_one_draw:  used by top_eigen_a_vs_rho, top_eigen_a_vs_lam1 in plot_maker_tali.py

def overlaps_A_one_draw(n, lam1, lam2, rho, mu, alpha=np.sqrt(0.5)):
    """One draw. Builds A = Y2 - I + 2 mu F1(x) for the four choices of x
         1) the true x_hat (top eigenvector of Y1)
         2) x_pg1  = m1 x1 + sqrt(1 - m1^2) g_perp    (g_perp orthogonal to x1)
         3) x_m1   = m1 x1
         4) x_pg12 = m1 x1 + sqrt(1 - m1^2) g_perp12  (g_perp12 orthogonal to x1 and x2)
    and returns |<x1, v>| for each of them, v = top eigenvector of A.
    All four use the same Y1, Y2."""
    S = TwoSpikes(n, lam1, lam2, rho, mu=mu, alpha=alpha)
    x1 = S.get_x1()
    x2 = S.get_x2()
    m1 = sts.m1_theory(lam1)

    # random unit vector orthogonal to x1
    g = np.random.normal(0, 1, n)
    g_perp = g - (g @ x1) * x1
    g_perp = g_perp / np.linalg.norm(g_perp)

    # random unit vector orthogonal to x1 and x2 (Gram-Schmidt)
    e2 = x2 - (x2 @ x1) * x1                  # part of x2 orthogonal to x1
    g_perp12 = g - (g @ x1) * x1
    if np.linalg.norm(e2) > 1e-8:             # if rho = 1, x2 = x1: nothing more to remove
        e2 = e2 / np.linalg.norm(e2)
        g_perp12 = g_perp12 - (g_perp12 @ e2) * e2
    g_perp12 = g_perp12 / np.linalg.norm(g_perp12)

    # the four choices of x
    _, x_hat = S.top_eigenvector(S.Y1)
    x_bbp = m1 * x1 + np.sqrt(1 - m1 ** 2) * g_perp        # x_pg1
    x_m1x1 = m1 * x1                                       # x_m1
    x_pg12 = m1 * x1 + np.sqrt(1 - m1 ** 2) * g_perp12

    # top eigenvector of A for each x (eigh sorts eigenvalues ascending, so the last column is the top one)
    _, V = np.linalg.eigh(S.A(x_hat, mu))
    overlap_xhat = abs(np.dot(x1, V[:, -1]))

    _, V = np.linalg.eigh(S.A(x_bbp, mu))
    overlap_bbp = abs(np.dot(x1, V[:, -1]))

    _, V = np.linalg.eigh(S.A(x_m1x1, mu))
    overlap_m1x1 = abs(np.dot(x1, V[:, -1]))

    _, V = np.linalg.eigh(S.A(x_pg12, mu))
    overlap_pg12 = abs(np.dot(x1, V[:, -1]))

    return overlap_xhat, overlap_bbp, overlap_m1x1, overlap_pg12

def overlaps_xhat_one_draw(n, lam1, lam2, rho, alpha=np.sqrt(0.5)):
    """One draw. Returns |<x_hat, x_pg1>| and |<x_hat, x_pg12>|, with
         x_hat  = top eigenvector of Y1
         x_pg1  = m1 x1 + sqrt(1 - m1^2) g_perp    (g_perp orthogonal to x1)
         x_pg12 = m1 x1 + sqrt(1 - m1^2) g_perp12  (g_perp12 orthogonal to x1 and x2)"""
    S = TwoSpikes(n, lam1, lam2, rho, alpha=alpha)
    x1 = S.get_x1()
    x2 = S.get_x2()
    m1 = sts.m1_theory(lam1)

    # random unit vector orthogonal to x1
    g = np.random.normal(0, 1, n)
    g_perp = g - (g @ x1) * x1
    g_perp = g_perp / np.linalg.norm(g_perp)

    # random unit vector orthogonal to x1 and x2 (Gram-Schmidt)
    e2 = x2 - (x2 @ x1) * x1                  # part of x2 orthogonal to x1
    g_perp12 = g - (g @ x1) * x1
    if np.linalg.norm(e2) > 1e-8:             # if rho = 1, x2 = x1: nothing more to remove
        e2 = e2 / np.linalg.norm(e2)
        g_perp12 = g_perp12 - (g_perp12 @ e2) * e2
    g_perp12 = g_perp12 / np.linalg.norm(g_perp12)

    _, x_hat = S.top_eigenvector(S.Y1)
    x_pg1 = m1 * x1 + np.sqrt(1 - m1 ** 2) * g_perp
    x_pg12 = m1 * x1 + np.sqrt(1 - m1 ** 2) * g_perp12

    overlap_pg1 = abs(np.dot(x_hat, x_pg1))
    overlap_pg12 = abs(np.dot(x_hat, x_pg12))
    return overlap_pg1, overlap_pg12


def top_eig_A_one_draw(n, lam1, lam2, rho, mu, alpha=np.sqrt(0.5)):
    """One draw. Same four choices of x as overlaps_A_one_draw
         1) the true x_hat (top eigenvector of Y1)
         2) x_pg1  = m1 x1 + sqrt(1 - m1^2) g_perp    (g_perp orthogonal to x1)
         3) x_m1   = m1 x1
         4) x_pg12 = m1 x1 + sqrt(1 - m1^2) g_perp12  (g_perp12 orthogonal to x1 and x2)
    but returns the top eigenvalue of A = Y2 - I + 2 mu F1(x) for each of them.
    All four use the same Y1, Y2."""
    S = TwoSpikes(n, lam1, lam2, rho, mu=mu, alpha=alpha)
    x1 = S.get_x1()
    x2 = S.get_x2()
    m1 = sts.m1_theory(lam1)

    # random unit vector orthogonal to x1
    g = np.random.normal(0, 1, n)
    g_perp = g - (g @ x1) * x1
    g_perp = g_perp / np.linalg.norm(g_perp)

    # random unit vector orthogonal to x1 and x2 (Gram-Schmidt)
    e2 = x2 - (x2 @ x1) * x1                  # part of x2 orthogonal to x1
    g_perp12 = g - (g @ x1) * x1
    if np.linalg.norm(e2) > 1e-8:             # if rho = 1, x2 = x1: nothing more to remove
        e2 = e2 / np.linalg.norm(e2)
        g_perp12 = g_perp12 - (g_perp12 @ e2) * e2
    g_perp12 = g_perp12 / np.linalg.norm(g_perp12)

    # the four choices of x
    _, x_hat = S.top_eigenvector(S.Y1)
    x_pg1 = m1 * x1 + np.sqrt(1 - m1 ** 2) * g_perp
    x_m1 = m1 * x1
    x_pg12 = m1 * x1 + np.sqrt(1 - m1 ** 2) * g_perp12

    # top eigenvalue of A for each x (eigvalsh sorts ascending, so [-1] is the top one)
    top_xhat = np.linalg.eigvalsh(S.A(x_hat, mu))[-1]
    top_pg1 = np.linalg.eigvalsh(S.A(x_pg1, mu))[-1]
    top_m1 = np.linalg.eigvalsh(S.A(x_m1, mu))[-1]
    top_pg12 = np.linalg.eigvalsh(S.A(x_pg12, mu))[-1]

    return top_xhat, top_pg1, top_m1, top_pg12


def eigvals_A_one_draw(n, lam1, lam2, rho, mu, alpha=np.sqrt(0.5)):
    """One draw. Returns ALL the eigenvalues of A = Y2 - I + 2 mu F1(x) for
         1) x_hat  = top eigenvector of Y1
         2) x_pg1  = m1 x1 + sqrt(1 - m1^2) g_perp    (g_perp orthogonal to x1)
         3) x_pg12 = m1 x1 + sqrt(1 - m1^2) g_perp12  (g_perp12 orthogonal to x1 and x2)
    All three use the same Y1, Y2. Used by bulk_A in plot_maker_tali.py."""
    S = TwoSpikes(n, lam1, lam2, rho, mu=mu, alpha=alpha)
    x1 = S.get_x1()
    x2 = S.get_x2()
    m1 = sts.m1_theory(lam1)

    # random unit vector orthogonal to x1
    g = np.random.normal(0, 1, n)
    g_perp = g - (g @ x1) * x1
    g_perp = g_perp / np.linalg.norm(g_perp)

    # random unit vector orthogonal to x1 and x2 (Gram-Schmidt)
    e2 = x2 - (x2 @ x1) * x1                  # part of x2 orthogonal to x1
    g_perp12 = g - (g @ x1) * x1
    if np.linalg.norm(e2) > 1e-8:             # if rho = 1, x2 = x1: nothing more to remove
        e2 = e2 / np.linalg.norm(e2)
        g_perp12 = g_perp12 - (g_perp12 @ e2) * e2
    g_perp12 = g_perp12 / np.linalg.norm(g_perp12)

    _, x_hat = S.top_eigenvector(S.Y1)
    x_pg1 = m1 * x1 + np.sqrt(1 - m1 ** 2) * g_perp
    x_pg12 = m1 * x1 + np.sqrt(1 - m1 ** 2) * g_perp12

    eig_xhat = np.linalg.eigvalsh(S.A(x_hat, mu))
    eig_pg1 = np.linalg.eigvalsh(S.A(x_pg1, mu))
    eig_pg12 = np.linalg.eigvalsh(S.A(x_pg12, mu))
    return eig_xhat, eig_pg1, eig_pg12


# ---------------------------------------------------------------- phase diagram of A (report, section 8.4)
# used by phase_A in plot_maker_tali.py

def n_outliers_one_draw(n, lam1, lam2, rho, mu, tol, alpha=np.sqrt(0.5)):
    """One draw. Number of eigenvalues of A(x_hat) = Y2 - I + 2 mu F1(x_hat) sticking out of the bulk,
    i.e. above the bulk edge c + 2 = 1 + 2 mu / n by more than tol (finite-n edge fluctuations ~ n^(-2/3))."""
    S = TwoSpikes(n, lam1, lam2, rho, mu=mu, alpha=alpha)
    _, x_hat = S.top_eigenvector(S.Y1)
    eigvals = np.linalg.eigvalsh(S.A(x_hat, mu))
    edge = 1 + 2 * mu / n
    # rho_t = <x2, x3>, with x3 the part of x_hat orthogonal to x1 (x_hat = m1 x1 + sqrt(1 - m1^2) x3, report Eq. 7.3)
    x1 = S.get_x1()
    x2 = S.get_x2()
    x_hat = x_hat * np.sign(x_hat @ x1)          # sign convention <x_hat, x1> >= 0 (A does not depend on it)
    x3 = x_hat - (x_hat @ x1) * x1
    x3 = x3 / np.linalg.norm(x3)
    rho_t = x2 @ x3
    return np.sum(eigvals > edge + tol), rho_t


def n_outliers_grid(lam1_values, lam2_values, rho, mu, n, tol, alpha=np.sqrt(0.5)):
    """Simulated number of outliers of A on the grid (one draw per point), shape (len(lam2_values), len(lam1_values)),
    and theta_1, theta_2 of the full B (sts.top_eig_B) with rho_t measured on the same draw."""
    Z = np.zeros((len(lam2_values), len(lam1_values)))
    Theta = np.zeros((len(lam2_values), len(lam1_values)))     # theta_max of the full B, with the measured rho_t
    Theta2 = np.zeros((len(lam2_values), len(lam1_values)))    # second eigenvalue theta_2 of the full B
    for i, lam2 in enumerate(lam2_values):
        for j, lam1 in enumerate(lam1_values):
            Z[i, j], rho_t = n_outliers_one_draw(n, lam1, lam2, rho, mu, tol, alpha=alpha)
            Theta[i, j] = sts.top_eig_B(lam1, lam2, rho, rho_t, mu, n)
            Theta2[i, j] = sts.top_eig_B(lam1, lam2, rho, rho_t, mu, n, k=-2)
    return Z, Theta, Theta2




# ---------------------------------------------------------------- heat map of m1^A = |<x1, x_hat_A>| in the (lam1, rho) plane (report Eq. 9.3)
# used by heat_overlap_A in plot_maker_tali.py

def overlap_A_grid(lam1_values, rho_values, lam2, mu, n, reps, alpha=np.sqrt(0.5)):
    """Simulated m1^A = |<x1, v>|, v = top eigenvector of A(x_hat) = Y2 - I + 2 mu F1(x_hat), x_hat = top eigenvector of Y1.
    Mean over reps draws per point, shape (len(rho_values), len(lam1_values))."""
    Z = np.zeros((len(rho_values), len(lam1_values)))
    for i, rho in enumerate(rho_values):
        for j, lam1 in enumerate(lam1_values):
            list_o = []
            for _ in range(reps):
                S = TwoSpikes(n, lam1, lam2, rho, mu=mu, alpha=alpha)
                _, x_hat = S.top_eigenvector(S.Y1)
                _, v = S.top_eigenvector(S.A(x_hat, mu))
                list_o.append(sts.overlap(S.get_x1(), v))
            Z[i, j] = np.mean(list_o)
    return Z




# ---------------------------------------------------------------- Method B: overlaps (report Section 10.3)
# used by heat_overlap_B and overlap_B_vs_lam1 in plot_maker_tali.py

def overlap_B_one_draw(n, lam1, lam2, rho, mu, alpha=np.sqrt(0.5)):
    """One draw. x_B from solve_norm_constrained, with
    A = Y2 - I + 2 mu F1(x_hat) (S.A) and b = 2 mu F1(x_hat) x_hat, x_hat = top eigenvector of Y1.
    Returns |<x_B, x1>|, |<x_B, x2>|, lam."""
    S = TwoSpikes(n, lam1, lam2, rho, mu=mu, alpha=alpha)
    _, x_hat = S.top_eigenvector(S.Y1)
    A = S.A(x_hat, mu)
    b = 2 * mu * S.fisher_MS(x_hat, lam1) @ x_hat
    x_B, lam = solve_norm_constrained(A, b)
    return sts.overlap(S.get_x1(), x_B), sts.overlap(S.get_x2(), x_B), lam


def overlap_B_grid(lam1_values, rho_values, lam2, mu, n, reps, which=1, alpha=np.sqrt(0.5)):
    """Simulated m_which^B, mean over reps draws, shape (len(rho_values), len(lam1_values))."""
    Z = np.zeros((len(rho_values), len(lam1_values)))
    for i, rho in enumerate(rho_values):
        for j, lam1 in enumerate(lam1_values):
            list_o = []
            for _ in range(reps):
                o1, o2, _ = overlap_B_one_draw(n, lam1, lam2, rho, mu, alpha=alpha)
                if which == 1:
                    list_o.append(o1)
                else:
                    list_o.append(o2)
            Z[i, j] = np.mean(list_o)
    return Z



# ---------------------------------------------------------------- heat map of m2^A = |<x2, x_hat_A>| in the (lam1, rho) plane (report Eq. 9.3)
# used by heat_overlap_A2 in plot_maker_tali.py

def overlap_A2_grid(lam1_values, rho_values, lam2, mu, n, reps, alpha=np.sqrt(0.5)):
    """Same as overlap_A_grid, but simulated m2^A = |<x2, v>|, v = top eigenvector of A(x_hat).
    Mean over reps draws per point, shape (len(rho_values), len(lam1_values))."""
    Z = np.zeros((len(rho_values), len(lam1_values)))
    for i, rho in enumerate(rho_values):
        for j, lam1 in enumerate(lam1_values):
            list_o = []
            for _ in range(reps):
                S = TwoSpikes(n, lam1, lam2, rho, mu=mu, alpha=alpha)
                _, x_hat = S.top_eigenvector(S.Y1)
                _, v = S.top_eigenvector(S.A(x_hat, mu))
                list_o.append(sts.overlap(S.get_x2(), v))
            Z[i, j] = np.mean(list_o)
    return Z



# ---------------------------------------------------------------- Method A: overlaps with x1 and x2 (same as sample_overlaps, for Method A)
# used by phase_method_A in plot_maker_tali.py

def sample_overlaps_A(n, lam1, lam2, rho, mu, reps, alpha=np.sqrt(0.5)):
    """Mean over reps of (|<v,x1>|, |<v,x2>|), v = top eigenvector of A(x_hat) = Y2 - I + 2 mu F1(x_hat),
    x_hat = top eigenvector of Y1 (Method A)."""
    o = np.zeros(2)
    for _ in range(reps):
        S = TwoSpikes(n, lam1, lam2, rho, mu=mu, alpha=alpha)
        _, x_hat = S.top_eigenvector(S.Y1)
        _, v = S.top_eigenvector(S.A(x_hat, mu))
        o[0] += sts.overlap(S.get_x1(), v)
        o[1] += sts.overlap(S.get_x2(), v)
    return o / reps



# ---------------------------------------------------------------- Method B: overlaps with x1 and x2 (same as sample_overlaps_A, for Method B)
# used by phase_method_B in plot_maker_tali.py

def sample_overlaps_B(n, lam1, lam2, rho, mu, reps, alpha=np.sqrt(0.5)):
    """Mean over reps of (|<x_B,x1>|, |<x_B,x2>|), x_B from overlap_B_one_draw (Method B)."""
    o = np.zeros(2)
    for _ in range(reps):
        o1, o2, _ = overlap_B_one_draw(n, lam1, lam2, rho, mu, alpha=alpha)
        o[0] += o1
        o[1] += o2
    return o / reps



# ---------------------------------------------------------------- heat maps of m1, m2 of the naive method in the (lam1, rho) plane (report Eq. 5.3)
# used by heat_overlap_naive in plot_maker_tali.py

def overlap_naive_grid(lam1_values, rho_values, lam2, n, reps, alpha=np.sqrt(0.5)):
    """Simulated m1 = |<x1, x_naive>| and m2 = |<x2, x_naive>|, x_naive = top eigenvector of Y (sample_overlaps).
    Mean over reps draws per point, two arrays of shape (len(rho_values), len(lam1_values))."""
    Z1 = np.zeros((len(rho_values), len(lam1_values)))
    Z2 = np.zeros((len(rho_values), len(lam1_values)))
    b = np.sqrt(1 - alpha ** 2) * lam2
    for i, rho in enumerate(rho_values):
        for j, lam1 in enumerate(lam1_values):
            a = alpha * lam1
            Z1[i, j], Z2[i, j] = sample_overlaps(n, a, b, rho, reps, alpha)
    return Z1, Z2



# ---------------------------------------------------------------- naive: top 2 eigenvalues of Y_naive and overlaps of the top eigenvector
# used by plot_maker_naive.py

def naive_one_draw(n, a, b, rho, alpha=np.sqrt(0.5)):
    """One draw of Y_naive = alpha Y1 + sqrt(1 - alpha^2) Y2 (a = alpha lam1, b = sqrt(1 - alpha^2) lam2).
    Returns [2 largest eigenvalues (descending), |<v,x1>|, |<v,x2>|], v = top eigenvector."""
    S = make(n, a, b, rho, alpha)
    w, V = top2(S.naive_matrix)
    return np.array([w[0], w[1], sts.overlap(S.get_x1(), V[:, 0]), sts.overlap(S.get_x2(), V[:, 0])])


def naive_sweep(vary, values, n, a, b, rho, reps):
    """naive_one_draw for every value of vary in {"a", "b", "rho"}: array (len(values), reps, 4)."""
    out = np.zeros((len(values), reps, 4))
    for j, v in enumerate(values):
        p = dict(a=a, b=b, rho=rho)
        p[vary] = v
        for r in range(reps):
            out[j, r] = naive_one_draw(n, p["a"], p["b"], p["rho"])
    return out


# ---------------------------------------------------------------- matrices A_+ / A_-: 3 eigenvalues and overlaps <u_l, x_i>
# used by plot_maker_Apm.py

def Apm_one_draw(n, lam1, lam2, rho, mus, alpha=np.sqrt(0.5)):
    """One draw (Y1, Y2, x1, x2), and for every mu in mus the matrix A = Y2 + 2 mu F1(x_hat) (S.A), x_hat = top eigvec of Y1.
    u_1, u_2, u_3 = eigenvectors of A with eigenvalues:
        mu > 0 (A_+): 3 largest
        mu < 0 (A_-): largest, smallest, second largest
    x3 = (x_hat - <x_hat,x1> x1) / norm (direction of x_hat orthogonal to x1).
    Returns array (len(mus), 3, 4): [l, 0] = eigenvalue of u_l, [l, 1 + i] = |<u_l, x_i>| (i = 1, 2, 3)."""
    S = TwoSpikes(n, lam1, lam2, rho, alpha=alpha)
    _, x_hat = S.top_eigenvector(S.Y1)
    x1, x2 = S.get_x1(), S.get_x2()
    x3 = x_hat - np.dot(x_hat, x1) * x1
    x3 /= np.linalg.norm(x3)
    out = np.zeros((len(mus), 3, 4))
    for k, mu in enumerate(mus):
        w, V = np.linalg.eigh(S.A(x_hat, mu))       # ascending
        idx = [-1, -2, -3] if mu > 0 else [-1, 0, -2]
        for l, i in enumerate(idx):
            out[k, l] = [w[i], sts.overlap(x1, V[:, i]), sts.overlap(x2, V[:, i]), sts.overlap(x3, V[:, i])]
    return out


def Apm_sweep(vary, values, n, lam1, lam2, rho, mus, reps):
    """Apm_one_draw for every value of vary in {"lam1", "lam2", "rho"}: array (len(values), reps, len(mus), 3, 4)."""
    out = np.zeros((len(values), reps, len(mus), 3, 4))
    for j, v in enumerate(values):
        p = dict(lam1=lam1, lam2=lam2, rho=rho)
        p[vary] = v
        for r in range(reps):
            out[j, r] = Apm_one_draw(n, p["lam1"], p["lam2"], p["rho"], mus)
    return out


def Apm_outliers_grid(lam1_values, lam2_values, rho, mus, n, reps, tol=0.1):
    """Numbers of right (> 2 + tol) and left (< -2 - tol) eigenvalues of A, for every mu in mus, mean over reps.
    Same draw for every mu. Array (len(mus), 2, len(lam2_values), len(lam1_values))."""
    out = np.zeros((len(mus), 2, len(lam2_values), len(lam1_values)))
    for i, lam2 in enumerate(lam2_values):
        for j, lam1 in enumerate(lam1_values):
            for _ in range(reps):
                S = TwoSpikes(n, lam1, lam2, rho)
                _, x_hat = S.top_eigenvector(S.Y1)
                for k, mu in enumerate(mus):
                    w = np.linalg.eigvalsh(S.A(x_hat, mu))
                    out[k, 0, i, j] += np.sum(w > 2 + tol) / reps
                    out[k, 1, i, j] += np.sum(w < -2 - tol) / reps
    return out


# ---------------------------------------------------------------- heat maps and "recovered signals" phase diagrams of naive, A and B
# used by plot_maker_methods.py

def overlaps_AB_one_draw(n, lam1, lam2, rho, mu_A, mu_B, alpha=np.sqrt(0.5)):
    """One draw (Y1, Y2, x1, x2), x_hat = top eigvec of Y1, shared by method A (mu_A > 0) and method B (mu_B < 0).
    A: top eigenvector of S.A(x_hat, mu_A) (as sample_overlaps_A).  B: solve_norm_constrained (as overlap_B_one_draw).
    Returns [m1^A, m2^A, m1^B, m2^B]."""
    S = TwoSpikes(n, lam1, lam2, rho, alpha=alpha)
    _, x_hat = S.top_eigenvector(S.Y1)
    x1, x2 = S.get_x1(), S.get_x2()
    _, v = S.top_eigenvector(S.A(x_hat, mu_A))
    b = 2 * mu_B * S.fisher_MS(x_hat, lam1) @ x_hat
    x_B, _ = solve_norm_constrained(S.A(x_hat, mu_B), b)
    return np.array([sts.overlap(x1, v), sts.overlap(x2, v), sts.overlap(x1, x_B), sts.overlap(x2, x_B)])


def overlaps_AB_grid(lam1_values, y_values, y_name, lam2, rho, mu_A, mu_B, n, reps, alpha=np.sqrt(0.5)):
    """Mean over reps of overlaps_AB_one_draw on the grid lam1_values x y_values, y_name = "rho" (lam2 fixed)
    or "lam2" (rho fixed). Array (len(y_values), len(lam1_values), 4)."""
    Z = np.zeros((len(y_values), len(lam1_values), 4))
    for i, y in enumerate(y_values):
        p = dict(lam2=lam2, rho=rho)
        p[y_name] = y
        for j, lam1 in enumerate(lam1_values):
            for _ in range(reps):
                Z[i, j] += overlaps_AB_one_draw(n, lam1, p["lam2"], p["rho"], mu_A, mu_B, alpha) / reps
    return Z


def naive_ab_grid(a_values, b_values, rho, n, reps, alpha=np.sqrt(0.5)):
    """sample_overlaps on the grid a_values x b_values (rho fixed). Array (len(b_values), len(a_values), 2)."""
    return np.array([[sample_overlaps(n, a, b, rho, reps, alpha) for a in a_values] for b in b_values])


def overlaps_AB_sweep(vary, values, n, lam1, lam2, rho, mu_A, mu_B, reps, alpha=np.sqrt(0.5)):
    """overlaps_AB_one_draw for every value of vary in {"lam1", "lam2", "rho"}: array (len(values), reps, 4)."""
    out = np.zeros((len(values), reps, 4))
    for j, v in enumerate(values):
        p = dict(lam1=lam1, lam2=lam2, rho=rho)
        p[vary] = v
        for r in range(reps):
            out[j, r] = overlaps_AB_one_draw(n, p["lam1"], p["lam2"], p["rho"], mu_A, mu_B, alpha)
    return out


# ---------------------------------------------------------------- tuned losses of naive, A, B (report section "optimal parameters")
# used by plot_maker_section6.py

def tuning_losses_one_draw(n, lam1, lam2, rho, alphas, mus, alpha=np.sqrt(0.5)):
    """One draw (Y1, Y2, x1, x2) and fresh observations Y'_l = lam_l x_l x_l^T + Z'_l of the same signals.
    Unbiased loss (minus the x-independent constants) -2 sum_l x^T Y'_l x of:
        naive: top eigvec of a Y1 + sqrt(1 - a^2) Y2, for a in alphas
        A    : top eigvec of S.A(x_hat, mu)              (mu = mu_R^A > 0), for mu in mus
        B    : solve_norm_constrained(S.A(x_hat, -mu), b) (A_-, mu_R^B = mu > 0), for mu in mus
    Returns (L_naive (len(alphas),), L_A (len(mus),), L_B (len(mus),))."""
    S = TwoSpikes(n, lam1, lam2, rho, alpha=alpha)
    Y1p = lam1 * np.outer(S.x1, S.x1) + S.symmetric_gaussian_matrix()
    Y2p = lam2 * np.outer(S.x2, S.x2) + S.symmetric_gaussian_matrix()

    def loss(x):
        x = x / np.linalg.norm(x)
        return -2 * (x @ Y1p @ x + x @ Y2p @ x)

    L_naive = np.array([loss(S.top_eigenvector(a * S.Y1 + np.sqrt(1 - a ** 2) * S.Y2)[1]) for a in alphas])
    _, x_hat = S.top_eigenvector(S.Y1)
    F1x = S.fisher_MS(x_hat, lam1) @ x_hat
    L_A = np.array([loss(S.top_eigenvector(S.A(x_hat, mu))[1]) for mu in mus])
    L_B = np.array([loss(solve_norm_constrained(S.A(x_hat, -mu), -2 * mu * F1x)[0]) for mu in mus])
    return L_naive, L_A, L_B


def tuning_losses_sweep(vary, values, n, lam1, lam2, rho, alphas, mus, reps):
    """tuning_losses_one_draw for every value of vary in {"lam1", "lam2", "rho"}.
    Returns (L_naive (len(values), reps, len(alphas)), L_A, L_B (len(values), reps, len(mus)))."""
    Ln = np.zeros((len(values), reps, len(alphas)))
    LA = np.zeros((len(values), reps, len(mus)))
    LB = np.zeros((len(values), reps, len(mus)))
    for j, v in enumerate(values):
        p = dict(lam1=lam1, lam2=lam2, rho=rho)
        p[vary] = v
        for r in range(reps):
            Ln[j, r], LA[j, r], LB[j, r] = tuning_losses_one_draw(n, p["lam1"], p["lam2"], p["rho"], alphas, mus)
    return Ln, LA, LB


def tuned_overlaps_one_draw(n, lam1, lam2, rho, alpha_opt, muA, muB):
    """One draw, overlaps (m1, m2) of naive (alpha = alpha_opt), method A (mu_R^A = muA > 0) and
    method B (mu_R^B = muB > 0, A_- with mu = -muB), each at its (theoretical) tuned parameter.
    Returns [m1_naive, m2_naive, m1_A, m2_A, m1_B, m2_B]."""
    S = TwoSpikes(n, lam1, lam2, rho, alpha=alpha_opt)
    x1, x2 = S.get_x1(), S.get_x2()
    _, v_naive = S.top_eigenvector(S.naive_matrix)
    _, x_hat = S.top_eigenvector(S.Y1)
    _, v_A = S.top_eigenvector(S.A(x_hat, muA))
    x_B, _ = solve_norm_constrained(S.A(x_hat, -muB), -2 * muB * S.fisher_MS(x_hat, lam1) @ x_hat)
    return np.array([sts.overlap(x1, v) if k == 0 else sts.overlap(x2, v)
                     for v in (v_naive, v_A, x_B) for k in (0, 1)])


def tuned_overlaps_grid(lam1_values, rho_values, lam2, params, n, reps):
    """Mean over reps of tuned_overlaps_one_draw on lam1_values x rho_values.
    params[i, j] = (alpha*, mu_R^A*, mu_R^B*) at (rho_values[i], lam1_values[j]). Array (len(rho), len(lam1), 6)."""
    Z = np.zeros((len(rho_values), len(lam1_values), 6))
    for i, rho in enumerate(rho_values):
        for j, lam1 in enumerate(lam1_values):
            for _ in range(reps):
                Z[i, j] += tuned_overlaps_one_draw(n, lam1, lam2, rho, *params[i, j]) / reps
    return Z
