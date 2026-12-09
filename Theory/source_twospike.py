import numpy as np
from scipy.optimize import brentq        # used by overlap_B_theory
#from scipy.optimize import brant


def eigval_P(a,b,rho):
    """Compute the theoretical eigenvalues of the matrix P."""
    thetap = (a+b)/2 + np.sqrt((a-b)**2/4 + a*b*rho**2)
    thetam = (a+b)/2 - np.sqrt((a-b)**2/4 + a*b*rho**2)
    # lam = (a+b)/2 +- sqrt((a-b)^2 /4 + ab rho^2)
    return thetap, thetam

def eigvect_P(a,b,x1,x2,rho):

    thetap, thetam = eigval_P(a,b,rho)

    rp = (thetap-a)/(a*rho)
    vp = x1 + rp * x2
    vp /= np.linalg.norm(vp)

    rm = (thetam-a)/(a*rho)
    vm = x1 + rm * x2
    vm /= np.linalg.norm(vm)

    return vp, vm

def eigval_Y(a,b,rho, c=0):
    """ Top eig of Y from BBP """
    th= eigval_P(a,b,rho)
    return [theta + 1/np.maximum(theta, 1e-12) +c if theta > 1 else 2
        for theta in th]

def overlap_Y_P(theta):
    theta = np.asarray(theta)
    return np.where(
        theta > 1 +1e-12,
        np.sqrt(1 - 1 / theta**2),
        0
    )

def overlap_naive_signal(theta, rho, a, b):
    """Overlaps |<v,x1>|, |<v,x2>| of the top eigenvector v of Y_naive (report Eq. 5.3), theta = theta_+ = eigval_P(a, b, rho)[0].
    v_+ = c1 x1 + c2 x2, (c1, c2) = (r, 1) / sqrt(r^2 + 2 rho r + 1), r = rho a / (theta - a)."""
    if abs(theta - a) < 1e-12:          # rho = 0 and a >= b: the top eigenvector of P is x1
        c1, c2 = 1.0, 0.0
    else:
        r = rho*a /(theta - a)
        N = np.sqrt(r**2 + 2*rho *r + 1)
        c1 = r/N
        c2 = 1/N                         # was abs(2): c2 was never computed
    ov = overlap_Y_P(theta)
    o1 = ov*theta*abs(c1)/a
    o2 = ov*theta*abs(c2)/b
    return o1, o2

def beta_value(mu, lambda1, m1, lambda2, rho):  # builds the beta matrix, diagonalizes it, returns the top eigenvalue
    """Top eigenvalue of the 3x3 matrix beta.

    beta is the low-rank part of A = Y2 + 2 mu F1(x),  x = m1 x1 + sqrt(1 - m1^2) g_perp,
    i.e.  lambda2 x2 x2^T + 2 mu (lambda1 - 1)^2 x x^T  (F1 = (lambda1 - 1)^2 x x^T, no 1/N terms),
    written in the orthonormal basis ( x1, (x2 - rho x1)/sqrt(1 - rho^2), g_perp ):

        beta11 = 2 mu (lambda1-1)^2 m1^2 + lambda2 rho^2
        beta22 = (1 - rho^2) lambda2
        beta33 = 2 mu (lambda1-1)^2 (1 - m1^2)
        beta12 = beta21 = lambda2 rho sqrt(1 - rho^2)
        beta13 = beta31 = 2 mu (lambda1-1)^2 m1 sqrt(1 - m1^2)
        beta23 = beta32 = 0

    Note: the top eigenvalue of A itself is then (BBP) theta + 1/theta if theta > 1,
    else the bulk edge 2, with theta = beta_value(...).
    """
    c = 2 * mu * (lambda1 - 1) ** 2
    s_rho = np.sqrt(max(0.0, 1 - rho ** 2))
    s_m = np.sqrt(max(0.0, 1 - m1 ** 2))
    beta = np.array([
        [c * m1 ** 2 + lambda2 * rho ** 2, lambda2 * rho * s_rho,    c * m1 * s_m],
        [lambda2 * rho * s_rho,            lambda2 * (1 - rho ** 2), 0.0],
        [c * m1 * s_m,                     0.0,                      c * (1 - m1 ** 2)],
    ])
    return np.linalg.eigvalsh(beta)[-1]

def overlap(x1, x2):
    return abs(np.dot(x1, x2))

def m1_theory(lam1):
    """BBP overlap between x1 and the top eigenvector of Y1: sqrt(1 - 1/lam1^2) if lam1 > 1, else 0."""
    if lam1 > 1:
        return np.sqrt(1 - 1 / lam1 ** 2)
    else:
        return 0.0


def semi_circle(z): #takes an array of values, return the semi circle for those values
    z = np.asarray(z)
    result = np.zeros_like(z, dtype=float)

    mask = np.abs(z) < 2 - 1e-12
    result[mask] = np.sqrt(4 - z[mask]**2) / (2 * np.pi) 

    return result


def overlap_A_theory(lam1, lam2, rho, mu):
    """Theoretical |<x1, v>|, v = top eigenvector of A, for x = x_hat or the BBP surrogate.
    beta is the same 3x3 matrix as in source_twospike.beta_value, in the basis
    (x1, (x2 - rho x1)/sqrt(1-rho^2), g_perp). With theta, u its top eigenvalue / eigenvector,
    BBP gives |<x1, v>| = sqrt(1 - 1/theta^2) * |u[0]| if theta > 1, else 0."""
    m1 = m1_theory(lam1)
    c = 2 * mu * (lam1 - 1) ** 2
    s_rho = np.sqrt(max(0.0, 1 - rho ** 2))
    s_m = np.sqrt(max(0.0, 1 - m1 ** 2))
    beta = np.array([
        [c * m1 ** 2 + lam2 * rho ** 2, lam2 * rho * s_rho,    c * m1 * s_m],
        [lam2 * rho * s_rho,            lam2 * (1 - rho ** 2), 0.0],
        [c * m1 * s_m,                  0.0,                   c * (1 - m1 ** 2)],
    ])
    w, U = np.linalg.eigh(beta)
    theta = w[-1]
    u = U[:, -1]
    if theta > 1:
        return np.sqrt(1 - 1 / theta ** 2) * abs(u[0])
    else:
        return 0.0


def top_eig_A_theory(lam1, lam2, rho, mu):
    """Theoretical top eigenvalue of A = Y2 + 2 mu F1(x), for x = x_hat, x_pg1 or x_pg12 (report: c = 0).
    theta = top eigenvalue of beta (beta_value). BBP: theta + 1/theta if theta > 1,
    else the bulk edge 2."""
    m1 = m1_theory(lam1)
    theta = beta_value(mu, lam1, m1, lam2, rho)
    if theta > 1:
        return theta + 1 / theta
    else:
        return 2.0


# ---------------------------------------------------------------- phase diagram of A (report, section 8.4)
# A = Lam x_hat x_hat^T + lam2 x2 x2^T + Z2, with <x_hat, x2> -> m1 rho (report: c = 0).
# Its signal eigenvalues are theta_{1,2} = eigval_P(Lam, lam2, m1 rho) (report Eq. theta_A),
# and theta_l gives an outlier iff |theta_l| > 1: on the right for theta_l > 1, on the left for theta_l < -1.
# Convention: mu > 0 -> A_+ (method A, mu = mu_R^A), mu < 0 -> A_- (method B, mu = -mu_R^B).
# theta_l crosses 1 iff p(1) = (Lam - 1)(lam2 - 1) - Lam lam2 m1^2 rho^2 = 0, i.e.
#     lam2 = (Lam - 1) / (Lam (1 - m1^2 rho^2) - 1).
# Since p(Lam) <= 0 and p(lam2) <= 0, Lam and lam2 both lie between theta_2 and theta_1, so
#     Lam < 1 branch: 0 outlier below the curve, 1 above  -> f_01
#     Lam > 1 branch: 1 outlier below the curve, 2 above  -> f_12 (exists only if Lam (1 - m1^2 rho^2) > 1)

def Lambda_theory(lam1, mu, n):
    """Lam = 2 mu (lam1 - 1)^2, weight of x_hat x_hat^T in A (report Eq. A_xP1, F1 without 1/n terms, as in TwoSpikes.fisher_MS).
    Lam < 0 for mu < 0 (method B). n is kept in the signature for compatibility, it is not used anymore."""
    return 2 * mu * (lam1 - 1) ** 2


def f_01(lam1, rho, mu, n):
    """Boundary 0 outlier (below) / 1 outlier (above) of A in the (lam1, lam2) plane:
    lam2 = (1 - Lam) / (1 - Lam (1 - m1^2 rho^2)), defined where Lam < 1 (nan elsewhere)."""
    Lam = Lambda_theory(lam1, mu, n)
    m1 = m1_theory(lam1)
    if Lam < 1:
        return (1 - Lam) / (1 - Lam * (1 - m1 ** 2 * rho ** 2))
    else:
        return np.nan


def f_12(lam1, rho, mu, n):
    """Boundary 1 outlier (below) / 2 outliers (above) of A in the (lam1, lam2) plane:
    lam2 = (Lam - 1) / (Lam (1 - m1^2 rho^2) - 1), defined where Lam (1 - m1^2 rho^2) > 1 (nan elsewhere)."""
    Lam = Lambda_theory(lam1, mu, n)
    m1 = m1_theory(lam1)
    if Lam * (1 - m1 ** 2 * rho ** 2) > 1:
        return (Lam - 1) / (Lam * (1 - m1 ** 2 * rho ** 2) - 1)
    else:
        return np.nan


def n_outliers_theory(lam1, lam2, rho, mu, n):
    """Number of outliers of A (= number of |theta_l| > 1, right and left), theta_l from eigval_P with a = Lam, b = lam2, rho -> m1 rho.
    For mu > 0 (method A) all theta_l >= 0, so this is the number of theta_l > 1."""
    Lam = Lambda_theory(lam1, mu, n)
    m1 = m1_theory(lam1)
    theta1, theta2 = eigval_P(Lam, lam2, m1 * rho)
    return int(abs(theta1) > 1) + int(abs(theta2) > 1)


def f_R(lam1, rho, mu, n):
    """Method B (mu < 0, Lam < 0): boundary of the right outlier of A_- (report Eq. fR_fL), right outlier iff lam2 > f_R:
    lam2 = (1 - Lam) / (1 - Lam (1 - m1^2 rho^2)), defined for Lam < 0 (nan elsewhere)."""
    Lam = Lambda_theory(lam1, mu, n)
    m1 = m1_theory(lam1)
    if Lam < 0:
        return (1 - Lam) / (1 - Lam * (1 - m1 ** 2 * rho ** 2))
    else:
        return np.nan


def f_L(lam1, rho, mu, n):
    """Method B (mu < 0): boundary of the left outlier of A_- (report Eq. fR_fL).
    Left outlier iff Lam (1 - m1^2 rho^2) <= -1, or Lam < -1 and lam2 < f_L, with
    lam2 = -(1 + Lam) / (1 + Lam (1 - m1^2 rho^2)), defined for -1/(1 - m1^2 rho^2) < Lam < -1 (nan elsewhere)."""
    Lam = Lambda_theory(lam1, mu, n)
    m1 = m1_theory(lam1)
    s = 1 - m1 ** 2 * rho ** 2
    if Lam < -1 and Lam * s > -1:
        return -(1 + Lam) / (1 + Lam * s)
    else:
        return np.nan




def top_eig_A_theory_report(lam1, lam2, rho, mu, n):
    """Top eigenvalue of A = Y2 + 2 mu F1 (report Prop. methodA (i), c = 0).
    Lam = 2 mu (lam1 - 1)^2, theta_max = theta_1 = eigval_P(Lam, lam2, m1 rho) (Eq. theta_A):
        theta_max + 1/theta_max   if theta_max > 1,
        2                         else.
    Same as top_eig_A_theory (the 1/n terms of F1 are not used anymore)."""
    Lam = Lambda_theory(lam1, mu, n)
    m1 = m1_theory(lam1)
    theta_max, theta_2 = eigval_P(Lam, lam2, m1 * rho)
    if theta_max > 1:
        return theta_max + 1 / theta_max
    else:
        return 2.0


def rho_tilde_theory(rho, n):
    """Typical size of rho_tilde = <x2, x3>, x3 a random unit vector orthogonal to x1:
    x2 - rho x1 has norm sqrt(1 - rho^2) and spreads over the n - 1 directions orthogonal to x1,
    so rho_tilde^2 ~ (1 - rho^2) / (n - 1) ~ (1 - rho^2) / n."""
    return np.sqrt((1 - rho ** 2) / n)


def beta_value_finite_n(mu, lambda1, m1, lambda2, rho, n, rho_tilde):
    """Top eigenvalue of the 3x3 matrix beta of report Appendix B.2 (Table 1), finite n:
    same as beta_value, but with rho_tilde = <x2, x3> kept (Lam = Lambda_theory = 2 mu (lambda1 - 1)^2):

        beta11 = Lam m1^2 + lambda2 rho^2
        beta22 = lambda2 (1 - rho^2 - rho_tilde^2)
        beta33 = Lam (1 - m1^2) + lambda2 rho_tilde^2
        beta12 = beta21 = lambda2 rho sqrt(1 - rho^2 - rho_tilde^2)
        beta13 = beta31 = Lam m1 sqrt(1 - m1^2) + lambda2 rho rho_tilde
        beta23 = beta32 = lambda2 rho_tilde sqrt(1 - rho^2 - rho_tilde^2)
    """
    Lam = Lambda_theory(lambda1, mu, n)
    s_rho = np.sqrt(max(0.0, 1 - rho ** 2 - rho_tilde ** 2))
    s_m = np.sqrt(max(0.0, 1 - m1 ** 2))
    beta = np.array([
        [Lam * m1 ** 2 + lambda2 * rho ** 2, lambda2 * rho * s_rho,                       Lam * m1 * s_m + lambda2 * rho * rho_tilde],
        [lambda2 * rho * s_rho,              lambda2 * s_rho ** 2,                        lambda2 * rho_tilde * s_rho],
        [Lam * m1 * s_m + lambda2 * rho * rho_tilde, lambda2 * rho_tilde * s_rho,         Lam * (1 - m1 ** 2) + lambda2 * rho_tilde ** 2],
    ])
    return np.linalg.eigvalsh(beta)[-1]


def top_eig_A_theory_finite_n(lam1, lam2, rho, mu, n, rho_tilde=None):
    """Top eigenvalue of A with the full beta of the appendix table (beta_value_finite_n), c = 0:
    theta + 1/theta if theta > 1, else 2.
    rho_tilde defaults to rho_tilde_theory(rho, n)."""
    if rho_tilde is None:
        rho_tilde = rho_tilde_theory(rho, n)
    m1 = m1_theory(lam1)
    theta = beta_value_finite_n(mu, lam1, m1, lam2, rho, n, rho_tilde)
    if theta > 1:
        return theta + 1 / theta
    else:
        return 2.0


def overlap_A_theory_report(lam1, lam2, rho, mu, n):
    """Overlap m1^A of Method A with x1 (report Eq. 9.3), x_hat = top eigenvector of Y1.
    Lam = 2 mu ((lam1 - 1)^2 + 1/n) (Eq. 8.4), theta_max = theta_1 = eigval_P(Lam, lam2, m1 rho) (Eq. 8.2),
    (c1, c2) = (r, 1) / sqrt(r^2 + 2 m1 rho r + 1), r = m1 rho Lam / (theta_max - Lam) (Eq. 8.7):
        m1^A = |m1 c1 + rho c2| sqrt(1 - theta_max^-2)
    for theta_max > 1, and 0 otherwise (overlap_Y_P)."""
    Lam = Lambda_theory(lam1, mu, n)
    m1 = m1_theory(lam1)
    theta_max, theta_2 = eigval_P(Lam, lam2, m1 * rho)
    if abs(theta_max - Lam) < 1e-12:      # m1 rho = 0 and Lam >= lam2: the top eigenvector of P is x_hat
        c1 = 1.0
        c2 = 0.0
    else:
        r = m1 * rho * Lam / (theta_max - Lam)
        N = np.sqrt(r ** 2 + 2 * m1 * rho * r + 1)
        c1 = r / N
        c2 = 1 / N
    ov = float(overlap_Y_P(theta_max))    # sqrt(1 - 1/theta_max^2) if theta_max > 1, else 0
    mA1 = abs(m1 * c1 + rho * c2) * ov
    return mA1


def top_eig_B(lam1, lam2, rho, rho_t, mu, n, k=-1):
    """Eigenvalue of the full 3x3 B of report Table 1 (k=-1: top theta_1, k=-2: second theta_2), i.e. with beta23 = beta32 != 0 when rho_t = <x2, x3> != 0.
    B = Lam v v^T + lam2 w w^T in the orthonormal basis e1 = x1, e3 = x3, e2 = (x2 - rho e1 - rho_t e3) / sqrt(1 - rho^2 - rho_t^2),
    with v = x_hat = (m1, 0, sqrt(1 - m1^2)) and w = x2 = (rho, sqrt(1 - rho^2 - rho_t^2), rho_t)."""
    Lam = Lambda_theory(lam1, mu, n)
    m1 = m1_theory(lam1)
    s_m = np.sqrt(1 - m1 ** 2)
    s_r = np.sqrt(max(0.0, 1 - rho ** 2 - rho_t ** 2))
    B = np.array([
        [Lam * m1 ** 2 + lam2 * rho ** 2,        lam2 * rho * s_r,    Lam * m1 * s_m + lam2 * rho * rho_t],
        [lam2 * rho * s_r,                       lam2 * s_r ** 2,     lam2 * rho_t * s_r],
        [Lam * m1 * s_m + lam2 * rho * rho_t,    lam2 * rho_t * s_r,  Lam * (1 - m1 ** 2) + lam2 * rho_t ** 2],
    ])
    return np.linalg.eigvalsh(B)[k]



# ---------------------------------------------------------------- Method B: overlaps (report Section 10.3, proof in Appendix B.3)
# x_B = Lam R_A(lam) x_hat, A = A_- = W + sum_l theta_l v_l v_l^T (report: c = 0, kappa = Lam), mu < 0 (Lam < 0).
# With S = S_W(lam) (Stieltjes transform of the semicircle), s_l = <v_l, x_hat>, q_il = <v_l, x_i>:
#     norm:      kappa^2 sum_l s_l^2 S^2 / ((1 - S^2) (1 - theta_l S)^2) = 1,   S in (0, S_star), S_star = min(1, 1/theta_1)
#     overlaps:  m_i^B = | kappa sum_l q_il s_l S / (1 - theta_l S) |
#     lam = S + 1/S;  hard case (s_top = 0): report Appendix, Step 6
# Here written with g = -S (same formulas, g(z) = (-z + sqrt(z^2 - 4)) / 2).
# used by heat_overlap_B and overlap_B_vs_lam1 in plot_maker_tali.py

def g_semicircle(z):
    """Stieltjes transform of the semicircle on [-2, 2], for real z > 2, with the sign convention g = -S_W. Value in (-1, 0)."""
    return (-z + np.sqrt(z ** 2 - 4)) / 2


def dg_semicircle(z):
    """Derivative g'(z) = g^2 / (1 - g^2) (from g^2 + z g + 1 = 0)."""
    g = g_semicircle(z)
    return g ** 2 / (1 - g ** 2)


def B_eig(lam1, lam2, rho, mu, n):
    """Eigenvalues theta (ascending) and eigenvectors V (columns) of the 3x3 matrix B,
    same B as top_eig_B with rho_t = 0, in the basis e1 = x1, e2 = (x2 - rho x1)/sqrt(1 - rho^2), e3 = x3."""
    Lam = Lambda_theory(lam1, mu, n)
    m1 = m1_theory(lam1)
    s_m = np.sqrt(1 - m1 ** 2)
    s_r = np.sqrt(max(0.0, 1 - rho ** 2))
    B = np.array([
        [Lam * m1 ** 2 + lam2 * rho ** 2, lam2 * rho * s_r, Lam * m1 * s_m],
        [lam2 * rho * s_r,                lam2 * s_r ** 2,  0.0],
        [Lam * m1 * s_m,                  0.0,              Lam * (1 - m1 ** 2)],
    ])
    theta, V = np.linalg.eigh(B)
    return theta, V


def overlap_B_theory(lam1, lam2, rho, mu, n):
    """Theoretical m1^B = |<x_B, x1>|, m2^B = |<x_B, x2>| and Lagrange multiplier lam of Method B.
    Convention: mu < 0 (A = A_-, mu = -mu_R^B), as in TwoSpikes. (mu > 0 gives the resolvent of A_+.)"""
    Lam = Lambda_theory(lam1, mu, n)
    m1 = m1_theory(lam1)
    c = 0.0              # report: no shift
    kappa = Lam          # x_B = Lam R_A(lam) x_hat (report Eq. xB_basisA)

    theta, V = B_eig(lam1, lam2, rho, mu, n)

    # x_hat, x1, x2 in the basis (e1, e2, e3), then in the eigenbasis of B
    x_hat = np.array([m1, 0.0, np.sqrt(1 - m1 ** 2)])
    x1 = np.array([1.0, 0.0, 0.0])
    x2 = np.array([rho, np.sqrt(max(0.0, 1 - rho ** 2)), 0.0])
    s = V.T @ x_hat
    q1 = V.T @ x1
    q2 = V.T @ x2

    # right end of the spectrum of A - c I: bulk edge 2, or the top outlier theta + 1/theta
    z_star = 2.0
    for l in range(3):
        if theta[l] > 1:
            z_star = max(z_star, theta[l] + 1 / theta[l])

    def Phi(z):
        """||x_B||^2 / kappa^2. Only the l with s_l != 0 enter (the others have no pole)."""
        g = g_semicircle(z)
        dg = dg_semicircle(z)
        total = 0.0
        for l in range(3):
            if abs(s[l]) > 1e-12:
                total += s[l] ** 2 * dg / (1 + theta[l] * g) ** 2
        return total

    def regular_overlap(z, q):
        """kappa sum_l q_l s_l g / (1 + theta_l g), over the l with s_l != 0."""
        g = g_semicircle(z)
        total = 0.0
        for l in range(3):
            if abs(s[l]) > 1e-12:
                total += q[l] * s[l] * g / (1 + theta[l] * g)
        return kappa * total

    z_lo = z_star + 1e-10
    if kappa ** 2 * Phi(z_lo) > 1:
        # standard case: unique root of kappa^2 Phi(z) = 1 on (z_star, inf)
        z_hi = z_star + 1.0
        while kappa ** 2 * Phi(z_hi) > 1:
            z_hi += 1.0
        z = brentq(lambda zz: kappa ** 2 * Phi(zz) - 1, z_lo, z_hi)
        mB1 = abs(regular_overlap(z, q1))
        mB2 = abs(regular_overlap(z, q2))
    else:
        # case s_1 = 0 (report Eq. B_hard): x_hat has no component on the top outlier (e.g. lam1 <= 1, or rho = 0),
        # the norm cannot reach 1 above z_star: lam sticks to the top outlier, and the missing norm
        # tau^2 = 1 - kappa^2 Phi goes on the top eigenvector u_top, with <u_top, x_i> -> sqrt(1 - theta^-2) q_i,top.
        # In these cases the regular part and the u_top part never overlap the same x_i, so we add the absolute values.
        z = z_star
        tau = np.sqrt(max(0.0, 1 - kappa ** 2 * Phi(z)))
        top = np.argmax(theta)
        ov = float(overlap_Y_P(theta[top]))      # sqrt(1 - 1/theta^2)
        mB1 = abs(regular_overlap(z, q1)) + tau * ov * abs(q1[top])
        mB2 = abs(regular_overlap(z, q2)) + tau * ov * abs(q2[top])

    lam = c + z
    return mB1, mB2, lam



def overlap_A2_theory_report(lam1, lam2, rho, mu, n):
    """Overlap m2^A of Method A with x2 (report Eq. 9.3), x_hat = top eigenvector of Y1.
    Same Lam, theta_max, (c1, c2) as overlap_A_theory_report:
        m2^A = |theta_max c2 / lam2| sqrt(1 - theta_max^-2)
    for theta_max > 1, and 0 otherwise (overlap_Y_P)."""
    Lam = Lambda_theory(lam1, mu, n)
    m1 = m1_theory(lam1)
    theta_max, theta_2 = eigval_P(Lam, lam2, m1 * rho)
    if abs(theta_max - Lam) < 1e-12:      # m1 rho = 0 and Lam >= lam2: the top eigenvector of P is x_hat
        c2 = 0.0
    else:
        r = m1 * rho * Lam / (theta_max - Lam)
        N = np.sqrt(r ** 2 + 2 * m1 * rho * r + 1)
        c2 = 1 / N
    ov = float(overlap_Y_P(theta_max))    # sqrt(1 - 1/theta_max^2) if theta_max > 1, else 0
    mA2 = abs(theta_max * c2 / lam2) * ov
    return mA2



def overlap_naive_theory_report(lam1, lam2, rho, alpha=np.sqrt(0.5)):
    """Overlaps of the naive estimator (top eigenvector of Y = alpha Y1 + sqrt(1 - alpha^2) Y2) with x1, x2 (report Eq. 5.3).
    a = alpha lam1, b = sqrt(1 - alpha^2) lam2, theta_+ = eigval_P(a, b, rho) (Eq. 5.2),
    (c1, c2) = (r, 1) / sqrt(r^2 + 2 rho r + 1), r = rho a / (theta_+ - a):
        m1 = |theta_+ c1 / a| sqrt(1 - theta_+^-2)
        m2 = |theta_+ c2 / b| sqrt(1 - theta_+^-2)
    for theta_+ > 1, and 0 otherwise (overlap_Y_P)."""
    a = alpha * lam1
    b = np.sqrt(1 - alpha ** 2) * lam2
    theta_p, theta_m = eigval_P(a, b, rho)
    if abs(theta_p - a) < 1e-12:          # rho = 0 and a >= b: the top eigenvector of P is x1
        c1 = 1.0
        c2 = 0.0
    else:
        r = rho * a / (theta_p - a)
        N = np.sqrt(r ** 2 + 2 * rho * r + 1)
        c1 = r / N
        c2 = 1 / N
    ov = float(overlap_Y_P(theta_p))      # sqrt(1 - 1/theta_+^2) if theta_+ > 1, else 0
    m1 = abs(theta_p * c1 / a) * ov
    m2 = abs(theta_p * c2 / b) * ov
    return m1, m2


def methodeA_overlap(lam1, lam2, rho, mu, method="theory"):
    """Final overlaps (m1_A, m2_A) = (|<x_hat_A, x1>|, |<x_hat_A, x2>|) of the method A estimator (n -> inf).

    method="theory"  : closed form of the report (section 9.2)
        Lambda    = 2 mu (lam1 - 1)^2,          m1 = sqrt(1 - 1/lam1^2)                          (8.1), (7.2)
        theta_max = (Lambda + lam2)/2 + sqrt( ((Lambda - lam2)/2)^2 + Lambda lam2 m1^2 rho^2 )    (8.2)
        r         = m1 rho Lambda / (theta_max - Lambda),
        (c1, c2)  = (r, 1) / sqrt(r^2 + 2 m1 rho r + 1)                                          (8.7)
        m1_A = |m1 c1 + rho c2| sqrt(1 - theta_max^-2),   m2_A = |theta_max c2 / lam2| sqrt(1 - theta_max^-2)   (9.3)

    method="numeric" : same thing, but the 3x3 matrix beta (= B of the report) is diagonalized numerically,
        in the orthonormal basis (e1, e2, e3) = (x1, (x2 - rho x1)/sqrt(1-rho^2), g_perp), so that
        x1 = e1, x2 = rho e1 + sqrt(1-rho^2) e2. With theta, u the top eigenvalue / eigenvector of beta:
        m1_A = sqrt(1 - theta^-2) |u[0]|,   m2_A = sqrt(1 - theta^-2) |rho u[0] + sqrt(1-rho^2) u[1]|.

    Both give the same result (checked to 1e-15), except in the degenerate case rho = 0 and Lambda = lam2,
    where the top eigenvector is not unique. m1_A = m2_A = 0 if theta_max <= 1.
    Returns (m1_A, m2_A)."""
    m1 = m1_theory(lam1)
    Lam = 2 * mu * (lam1 - 1) ** 2

    if method == "theory":
        a = m1 * rho                                        # <x_hat_P1, x2>
        theta = (Lam + lam2) / 2 + np.sqrt(((Lam - lam2) / 2) ** 2 + Lam * lam2 * a ** 2)
        if theta <= 1:
            return 0.0, 0.0
        s = np.sqrt(1 - 1 / theta ** 2)
        if a == 0:                                          # decoupled spikes: v = x_hat_P1 or x2
            c1, c2 = (1.0, 0.0) if Lam > lam2 else (0.0, 1.0)
            return s * abs(m1 * c1 + rho * c2), s * abs(a * c1 + c2)
        r = a * Lam / (theta - Lam)
        N = np.sqrt(r ** 2 + 2 * a * r + 1)
        c1, c2 = r / N, 1 / N
        return s * abs(m1 * c1 + rho * c2), s * abs(theta * c2 / lam2)

    elif method == "numeric":
        s_rho = np.sqrt(max(0.0, 1 - rho ** 2))
        s_m = np.sqrt(max(0.0, 1 - m1 ** 2))
        beta = np.array([
            [Lam * m1 ** 2 + lam2 * rho ** 2, lam2 * rho * s_rho,    Lam * m1 * s_m],
            [lam2 * rho * s_rho,              lam2 * (1 - rho ** 2), 0.0],
            [Lam * m1 * s_m,                  0.0,                   Lam * (1 - m1 ** 2)],
        ])
        w, U = np.linalg.eigh(beta)
        theta, u = w[-1], U[:, -1]
        if theta <= 1:
            return 0.0, 0.0
        s = np.sqrt(1 - 1 / theta ** 2)
        return s * abs(u[0]), s * abs(rho * u[0] + s_rho * u[1])

    else:
        raise ValueError('method must be "theory" or "numeric"')


# ---------------------------------------------------------------- optimal mu for method A (section 11)
def dmA2_dmu_theory(lam1, lam2, rho, mu):
    """Analytical derivatives (d(m1_A^2)/dmu, d(m2_A^2)/dmu) of the method A overlaps of section 9.2
    (chain rule on eqs. 8.2, 8.7, 9.3, with Lambda = 2 mu (lam1-1)^2, so d/dmu = 2 (lam1-1)^2 d/dLambda):
        D       = sqrt(((Lambda - lam2)/2)^2 + Lambda lam2 a^2),          a = m1 rho
        theta'  = 1/2 + ((Lambda - lam2)/2 + lam2 a^2) / (2 D)
        r'      = a [ (theta - Lambda) - Lambda (theta' - 1) ] / (theta - Lambda)^2
        N^2     = r^2 + 2 a r + 1,   c2 = 1/N,   c1 = r/N
        c2'     = -(r + a) r' / N^3,  c1' = r' c2 + r c2'
        (s^2)'  = 2 theta' / theta^3,  s^2 = 1 - theta^-2
        (m1_A^2)' = 2 q1 (m1 c1' + rho c2') s^2 + q1^2 (s^2)',          q1 = m1 c1 + rho c2
        (m2_A^2)' = 2 q2 (theta' c2 + theta c2') / lam2 s^2 + q2^2 (s^2)',  q2 = theta c2 / lam2
    (' = d/dLambda). Returns (0, 0) if theta_max <= 1 (no outlier, overlaps = 0)."""
    m1 = m1_theory(lam1)
    dLam = 2 * (lam1 - 1) ** 2                              # dLambda/dmu
    Lam = dLam * mu
    a = m1 * rho
    if a == 0:                                              # decoupled spikes: finite difference fallback
        h = 1e-6 * max(mu, 1e-6)
        mp, mm = np.array(methodeA_overlap(lam1, lam2, rho, mu + h)), np.array(methodeA_overlap(lam1, lam2, rho, max(mu - h, 0)))
        return tuple((mp ** 2 - mm ** 2) / (mu + h - max(mu - h, 0)))
    D = np.sqrt(((Lam - lam2) / 2) ** 2 + Lam * lam2 * a ** 2)
    theta = (Lam + lam2) / 2 + D
    if theta <= 1:
        return 0.0, 0.0
    dth = 0.5 + ((Lam - lam2) / 2 + lam2 * a ** 2) / (2 * D)
    r = a * Lam / (theta - Lam)
    dr = a * ((theta - Lam) - Lam * (dth - 1)) / (theta - Lam) ** 2
    N = np.sqrt(r ** 2 + 2 * a * r + 1)
    c1, c2 = r / N, 1 / N
    dc2 = -(r + a) * dr / N ** 3
    dc1 = dr * c2 + r * dc2
    s2 = 1 - 1 / theta ** 2
    ds2 = 2 * dth / theta ** 3
    q1 = m1 * c1 + rho * c2
    q2 = theta * c2 / lam2
    dm1A2 = 2 * q1 * (m1 * dc1 + rho * dc2) * s2 + q1 ** 2 * ds2
    dm2A2 = 2 * q2 * (dth * c2 + theta * dc2) / lam2 * s2 + q2 ** 2 * ds2
    return dm1A2 * dLam, dm2A2 * dLam


def loss_eval_A_theory(mu, lam1, lam2, rho, alpha=np.sqrt(0.5), p=1):
    """Theoretical evaluation loss of method A (n -> inf), mu-dependent part, eq. (11.2):
        L(mu) = sum_l w_l lam_l^p (1 - 2 m_l^2) - sum_l w_l lam_l^p,   w1 = alpha, w2 = sqrt(1-alpha^2)
              = -2 [ w1 lam1^p m1_A^2 + w2 lam2^p m2_A^2 ]
    p = 2: weights lam_l^2, as written in eq. (11.2) of the report.
    p = 1: weights lam_l, what the expansion ||Y_l - x x^T||^2 = lam_l^2 - 2 lam_l m_l^2 + 1 + (noise) gives,
           i.e. what TwoSpikes.Loss_eval_2 computes (up to the noise term -2 x^T Z_l x).
    alpha: same weights as Loss_eval_2 (alpha = sqrt(1/2) -> both tasks weighted equally)."""
    w1, w2 = alpha, np.sqrt(1 - alpha ** 2)
    m1A, m2A = methodeA_overlap(lam1, lam2, rho, mu)
    return -2 * (w1 * lam1 ** p * m1A ** 2 + w2 * lam2 ** p * m2A ** 2)


def dloss_dmu_A_theory(mu, lam1, lam2, rho, alpha=np.sqrt(0.5), p=1):
    """Optimality condition, eq. (11.4) of the report, analytical form:
        dL/dmu = -2 sum_l w_l lam_l^p d(m_l^2)/dmu,   with d(m_l^2)/dmu from dmA2_dmu_theory.
    Its zero (sign change - to +) is the optimal mu*.
    (The report writes -4 sum lam_l^2 dm_l^2/dmu: the factor is 2 for d(m_l^2), 4 only if it means m_l dm_l.
     The prefactor does not change the zero.)"""
    w1, w2 = alpha, np.sqrt(1 - alpha ** 2)
    d1, d2 = dmA2_dmu_theory(lam1, lam2, rho, mu)
    return -2 * (w1 * lam1 ** p * d1 + w2 * lam2 ** p * d2)


def mu_opt_A_theory(lam1, lam2, rho, alpha=np.sqrt(0.5), p=1, mu_min=1e-3, mu_max=1e2):
    """Zero of dloss_dmu_A_theory (sign change from - to +, i.e. a minimum of L). None if no crossing."""
    from scipy.optimize import brentq
    grid = np.geomspace(mu_min, mu_max, 400)
    g = np.array([dloss_dmu_A_theory(m, lam1, lam2, rho, alpha, p) for m in grid])
    idx = np.where((g[:-1] < 0) & (g[1:] >= 0))[0]
    if len(idx) == 0:
        return None
    i = idx[0]
    return brentq(lambda m: dloss_dmu_A_theory(m, lam1, lam2, rho, alpha, p), grid[i], grid[i + 1])



# ---------------------------------------------------------------- evaluation losses: biased vs unbiased (section 11, appendix C)
def naive_theory(alpha, lam1, lam2, rho):
    """Naive method (n -> inf), as a function of the importance factor alpha (section 5, appendix C.2).
    Y = alpha Y1 + sqrt(1-alpha^2) Y2,  a = alpha lam1,  b = sqrt(1-alpha^2) lam2.
    B (2x2, basis e1 = x1, e2 = (x2 - rho x1)/sqrt(1-rho^2)) is diagonalized numerically:
        m1 = s |u0|,  m2 = s |rho u0 + sqrt(1-rho^2) u1|,  s = sqrt(1 - theta^-2)          (B.3)
    Noise terms (C.6): eps1 = 2 alpha / theta,  eps2 = 2 sqrt(1-alpha^2) / theta
    (theta <= 1: no outlier, m = 0 and x^T Z x -> 2, the bulk edge, i.e. theta -> 1 in the formula).
    Returns (m1, m2, eps1, eps2)."""
    a, b = alpha * lam1, np.sqrt(1 - alpha ** 2) * lam2
    sr = np.sqrt(max(0.0, 1 - rho ** 2))
    B = np.array([[a + b * rho ** 2, b * rho * sr],
                  [b * rho * sr,     b * sr ** 2]])
    w, U = np.linalg.eigh(B)
    theta, u = w[-1], U[:, -1]
    s = np.sqrt(1 - 1 / theta ** 2) if theta > 1 else 0.0
    th = max(theta, 1.0)
    return s * abs(u[0]), s * abs(rho * u[0] + sr * u[1]), 2 * alpha / th, 2 * np.sqrt(1 - alpha ** 2) / th


def methodA_theory(mu, lam1, lam2, rho):
    """Method A (n -> inf), as a function of mu_R (sections 8-9, appendix C.3).
    B (3x3, basis e1 = x1, e2 = (x2 - rho x1)/sqrt(1-rho^2), e3 = x3) diagonalized numerically, top (theta, u):
        m1A = s |u0|,  m2A = s |rho u0 + sqrt(1-rho^2) u1|,  m3A = s |u2|
        q_s = <x_A, x^(1)> = s (m1 u0 + sqrt(1-m1^2) u2)                                     (C.9)
    Noise terms: eps2 = 2 / theta (C.16),  eps1 = 2 q_s m3A = 2 q_s s u2 (C.28, signed).
    Returns (m1A, m2A, eps1, eps2)."""
    m1 = m1_theory(lam1)
    Lam = 2 * mu * (lam1 - 1) ** 2
    sr = np.sqrt(max(0.0, 1 - rho ** 2))
    sm = np.sqrt(max(0.0, 1 - m1 ** 2))
    B = np.array([[Lam * m1 ** 2 + lam2 * rho ** 2, lam2 * rho * sr, Lam * m1 * sm],
                  [lam2 * rho * sr,                 lam2 * sr ** 2,  0.0],
                  [Lam * m1 * sm,                   0.0,             Lam * sm ** 2]])
    w, U = np.linalg.eigh(B)
    theta, u = w[-1], U[:, -1]
    if theta <= 1:
        return 0.0, 0.0, 0.0, 2.0
    s = np.sqrt(1 - 1 / theta ** 2)
    qs = s * (m1 * u[0] + sm * u[2])
    return s * abs(u[0]), s * abs(rho * u[0] + sr * u[1]), 2 * qs * s * u[2], 2 / theta


def losses_theory(m1, m2, eps1, eps2, lam1, lam2):
    """(L_eval, L_biased) - cst, unweighted sum over the two tasks (eqs. 11.2, 11.4):
        L_eval   = -2 (lam1 m1^2 + lam2 m2^2)
        L_biased = L_eval - 2 (eps1 + eps2)"""
    L = -2 * (lam1 * m1 ** 2 + lam2 * m2 ** 2)
    return L, L - 2 * (eps1 + eps2)


# ---------------------------------------------------------------- tuned losses (theory, vectorized over the parameter grid)
def _overlaps_from_beta(B, rho):
    """Stack of beta matrices (..., k, k) in the basis e1 = x1, e2 = (x2 - rho x1)/sqrt(1-rho^2), ...
    Returns (m1, m2) of the top eigenvector after BBP: s |u0|, s |rho u0 + sqrt(1-rho^2) u1|, s = sqrt(1 - theta^-2)."""
    w, U = np.linalg.eigh(B)
    theta, u = w[..., -1], U[..., :, -1]
    s = np.sqrt(np.clip(1 - 1 / np.maximum(theta, 1e-12) ** 2, 0, None)) * (theta > 1)
    sr = np.sqrt(max(0.0, 1 - rho ** 2))
    return s * np.abs(u[..., 0]), s * np.abs(rho * u[..., 0] + sr * u[..., 1])


def loss_tuned_naive_theory(lam1, lam2, rho, alphas=np.linspace(0, 1, 201)):
    """min over alpha of L_eval = -2 (lam1 m1^2 + lam2 m2^2) for the naive method. Returns (L*, alpha*)."""
    a, b = alphas * lam1, np.sqrt(1 - alphas ** 2) * lam2
    sr = np.sqrt(max(0.0, 1 - rho ** 2))
    B = np.zeros((len(alphas), 2, 2))
    B[:, 0, 0] = a + b * rho ** 2
    B[:, 0, 1] = B[:, 1, 0] = b * rho * sr
    B[:, 1, 1] = b * sr ** 2
    m1, m2 = _overlaps_from_beta(B, rho)
    L = -2 * (lam1 * m1 ** 2 + lam2 * m2 ** 2)
    k = np.argmin(L)
    return L[k], alphas[k]


def loss_tuned_A_theory(lam1, lam2, rho, mus=np.geomspace(1e-2, 1e3, 301)):
    """min over mu_R of L_eval = -2 (lam1 m1A^2 + lam2 m2A^2) for method A (same beta as methodA_theory).
    Returns (L*, mu*)."""
    m1 = m1_theory(lam1)
    Lam = 2 * mus * (lam1 - 1) ** 2
    sr = np.sqrt(max(0.0, 1 - rho ** 2))
    sm = np.sqrt(max(0.0, 1 - m1 ** 2))
    B = np.zeros((len(mus), 3, 3))
    B[:, 0, 0] = Lam * m1 ** 2 + lam2 * rho ** 2
    B[:, 0, 1] = B[:, 1, 0] = lam2 * rho * sr
    B[:, 0, 2] = B[:, 2, 0] = Lam * m1 * sm
    B[:, 1, 1] = lam2 * sr ** 2
    B[:, 2, 2] = Lam * sm ** 2
    m1A, m2A = _overlaps_from_beta(B, rho)
    L = -2 * (lam1 * m1A ** 2 + lam2 * m2A ** 2)
    k = np.argmin(L)
    return L[k], mus[k]


# ---------------------------------------------------------------- Fisher estimator (Celia): top eigenvector of alpha F1 + sqrt(1-alpha^2) F2
# F_l = F_MS(x_hat_l) = a_l x_hat_l x_hat_l^T + I/n, x_hat_l = top eigenvector of Y_l. Tuned optimisation helpers first.

def minimize_on_grid(f, grid, log=True):
    """min of f over [grid[0], grid[-1]]: grid search, then minimize_scalar (bounded) between the two neighbours
    of the best grid point (in log scale if log). A plain grid misses narrow minima (moire patterns in heatmaps).
    Returns (f*, x*)."""
    from scipy.optimize import minimize_scalar
    vals = np.array([f(x) for x in grid])
    k = int(np.argmin(vals))
    lo, hi = grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)]
    if log:
        r = minimize_scalar(lambda t: f(np.exp(t)), bounds=(np.log(lo), np.log(hi)), method="bounded",
                            options=dict(xatol=1e-4))
        x = np.exp(r.x)
    else:
        r = minimize_scalar(f, bounds=(lo, hi), method="bounded", options=dict(xatol=1e-5))
        x = r.x
    return (r.fun, x) if r.fun < vals[k] else (vals[k], grid[k])


def loss_tuned_B_theory(lam1, lam2, rho, n, sign=-1, mus=np.geomspace(1e-2, 1e4, 81)):
    """min over mu_R of L_eval = -2 (lam1 m1B^2 + lam2 m2B^2) for method B (sign -1: new convention, +1: old),
    refined with minimize_on_grid. The new method B needs large mu_R (up to ~ 1e3), hence the wide grid.
    Returns (L*, mu*)."""
    def L(mu):
        a, b = overlap_B_theory_signed(lam1, lam2, rho, mu, n, sign)
        return -2 * (lam1 * a ** 2 + lam2 * b ** 2)
    Lmin, mu_opt = minimize_on_grid(L, mus, log=True)
    return Lmin, sign * mu_opt        # signed mu (< 0 for method B), as passed to TwoSpikes


def overlap_B_theory_signed(lam1, lam2, rho, mu, n, sign=-1):
    """(m1^B, m2^B) of overlap_B_theory with mu -> sign * mu: mu is the (positive) mu_R^B,
    sign = -1 gives A_- (method B of the report), sign = +1 the old version with A_+."""
    return overlap_B_theory(lam1, lam2, rho, sign * mu, n)[:2]


def loss_tuned_A_theory_refined(lam1, lam2, rho, mus=np.geomspace(1e-2, 1e4, 2001)):
    """Same as loss_tuned_A_theory, refined with minimize_on_grid (same mu_R range as loss_tuned_B_theory).
    The loss of method A has several local minima in mu_R (the top eigenvector jumps from one outlier to the other),
    so the global minimum is first located on a dense grid (vectorized loss_tuned_A_theory), then refined."""
    def L(mu):
        a, b = methodA_theory(mu, lam1, lam2, rho)[:2]
        return -2 * (lam1 * a ** 2 + lam2 * b ** 2)
    _, mu0 = loss_tuned_A_theory(lam1, lam2, rho, mus)
    k = int(np.searchsorted(mus, mu0))
    return minimize_on_grid(L, mus[max(k - 1, 0):k + 2], log=True)


def loss_tuned_naive_theory_refined(lam1, lam2, rho, alphas=np.linspace(0, 1, 81)):
    """Same as loss_tuned_naive_theory, refined with minimize_on_grid."""
    def L(al):
        a, b = naive_theory(al, lam1, lam2, rho)[:2]
        return -2 * (lam1 * a ** 2 + lam2 * b ** 2)
    return minimize_on_grid(L, alphas, log=False)


# F_l = a_l x_hat_l x_hat_l^T + I/n (a_l = (lam_l - 1)^2 + 1/n), x_hat_l = top eigenvector of Y_l (single-task step).
# The top eigenvector of alpha F1 + sqrt(1-alpha^2) F2 is a combination x_hat_1 + t x_hat_2 (t >= 0 after sign alignment),
# and t sweeps [0, inf) when alpha sweeps [1, 0]: once tuned, it is the same as the merge x_hat_1 + t x_hat_2.
# BBP: x_hat_l = m_l x_l + sqrt(1 - m_l^2) z_l (z_l independent noise), m_l = m1_theory(lam_l).

def fisher_overlaps(t, lam1, lam2, rho):
    """Overlaps (M1, M2) of x_hat_1 + t x_hat_2 (normalised) with x1, x2."""
    m1, m2 = m1_theory(lam1), m1_theory(lam2)
    N = np.sqrt(1 + t ** 2 + 2 * t * m1 * m2 * rho)
    return (m1 + t * m2 * rho) / N, (m1 * rho + t * m2) / N


def loss_tuned_fisher_theory(lam1, lam2, rho, phis=np.linspace(0, np.pi / 2, 401)):
    """min over the weight of L_eval = -2 (lam1 M1^2 + lam2 M2^2) for the Fisher estimator, t = tan(phi) in [0, inf].
    Returns (L*, t*)."""
    def L(phi):
        M1, M2 = fisher_overlaps(np.tan(min(phi, np.pi / 2 - 1e-12)), lam1, lam2, rho)
        return -2 * (lam1 * M1 ** 2 + lam2 * M2 ** 2)
    Lmin, phi = minimize_on_grid(L, phis, log=False)
    return Lmin, np.tan(min(phi, np.pi / 2 - 1e-12))


def fisher_topeig_overlaps(alpha, lam1, lam2, rho, n=400):
    """Overlaps (M1, M2) with x1, x2 of the top eigenvector of alpha F1 + sqrt(1-alpha^2) F2 (F_l = F_MS(x_hat_l)),
    with the asymptotic x_hat_l = m_l x_l + sqrt(1 - m_l^2) z_l written in R^4 (x1, x2 correlated, z1, z2 independent).
    Same family as fisher_overlaps (x_hat_1 + t x_hat_2), parametrised by alpha as in the simulations."""
    m1, m2 = m1_theory(lam1), m1_theory(lam2)
    x1 = np.array([1.0, 0.0, 0.0, 0.0])
    x2 = np.array([rho, np.sqrt(max(0.0, 1 - rho ** 2)), 0.0, 0.0])
    h1 = m1 * x1 + np.sqrt(1 - m1 ** 2) * np.array([0.0, 0.0, 1.0, 0.0])
    h2 = m2 * x2 + np.sqrt(1 - m2 ** 2) * np.array([0.0, 0.0, 0.0, 1.0])
    a1, a2 = (lam1 - 1) ** 2 + 1 / n, (lam2 - 1) ** 2 + 1 / n
    M = alpha * a1 * np.outer(h1, h1) + np.sqrt(max(0.0, 1 - alpha ** 2)) * a2 * np.outer(h2, h2)
    v = np.linalg.eigh(M)[1][:, -1]
    return abs(v @ x1), abs(v @ x2)


def loss_tuned_fisher_alpha_theory(lam1, lam2, rho, n=400, alphas=np.linspace(0, 1, 401)):
    """min over alpha of L_eval for the Fisher estimator (top eigenvector of alpha F1 + sqrt(1-alpha^2) F2).
    Same L* as loss_tuned_fisher_theory, but returns alpha* (the parameter of the simulations). Returns (L*, alpha*)."""
    def L(al):
        M1, M2 = fisher_topeig_overlaps(al, lam1, lam2, rho, n)
        return -2 * (lam1 * M1 ** 2 + lam2 * M2 ** 2)
    return minimize_on_grid(L, alphas, log=False)


# ---------------------------------------------------------------- matrices A_+ (mu > 0) and A_- (mu < 0): all 3 theta_l and overlaps <u_l, x_i>
# used by plot_maker_Apm.py

def Apm_theory(lam1, lam2, rho, mu):
    """Spikes of A = Y2 + 2 mu F1(x_hat) = Lam x_hat x_hat^T + lam2 x2 x2^T + Z2, x_hat = m1 x1 + sqrt(1 - m1^2) x3.
    theta_l = eigenvalues of B (B_eig), ordered as:
        A_+ (mu > 0): theta_1 >= theta_2 >= theta_3 = 0
        A_- (mu < 0): theta_1 > 0 (right), theta_2 < 0 (left), theta_3 = 0
    Returns
        theta (3,)    : theta_l
        eig (3,)      : outlier theta_l + 1/theta_l if |theta_l| > 1, else bulk edge 2 sign(theta_l) (+2 for theta_l = 0)
        ov (3, 3)     : ov[l, i] = |<u_l, x_i>| = |<v_l, x_i>| sqrt(1 - theta_l^-2) if |theta_l| > 1, else 0
                        (i = 0, 1, 2 for x1, x2, x3; v_l = eigenvector of B in the basis x1, (x2 - rho x1)/sqrt(1-rho^2), x3)."""
    t, V = B_eig(lam1, lam2, rho, mu, None)          # ascending
    i0 = int(np.argmin(abs(t)))                       # theta_3 = 0 (B has rank 2)
    others = [i for i in range(3) if i != i0]
    order = [others[1], others[0], i0]                # A_+: largest, second, 0   A_-: right (>0), left (<0), 0
    theta = t[order]
    V = V[:, order]
    s_r = np.sqrt(max(0.0, 1 - rho ** 2))
    v_x = np.array([V[0], rho * V[0] + s_r * V[1], V[2]]).T     # v_x[l, i] = <v_l, x_i>
    eig = np.zeros(3)
    ov = np.zeros((3, 3))
    for l in range(3):
        if abs(theta[l]) > 1:
            eig[l] = theta[l] + 1 / theta[l]
            ov[l] = abs(v_x[l]) * np.sqrt(1 - 1 / theta[l] ** 2)
        else:
            eig[l] = -2.0 if theta[l] < -1e-9 else 2.0     # theta_3 = 0 can come out as -1e-16
    return theta, eig, ov


def loss_tuned_B_theory_safe(lam1, lam2, rho, n, sign=-1, mus=np.geomspace(1e-2, 1e4, 81)):
    """Same as loss_tuned_B_theory, but the mu_R where overlap_B_theory is numerically unstable (an overlap > 1,
    happens at lam1 ~ 1 (Lam ~ 0, b ~ 0) together with lam2 ~ 1 (outlier at the bulk edge)) are excluded.
    Returns (L*, signed mu*)."""
    def L(mu):
        a, b = overlap_B_theory_signed(lam1, lam2, rho, mu, n, sign)
        if a > 1 + 1e-9 or b > 1 + 1e-9:
            return np.inf
        return -2 * (lam1 * a ** 2 + lam2 * b ** 2)
    Lmin, mu_opt = minimize_on_grid(L, mus, log=True)
    return Lmin, sign * mu_opt
