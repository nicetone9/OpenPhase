"""Task 2 reference implementation: phase diagram inference from the measured points of one diagram.

Implements the Task 2 Methods: outcomes t = 2y - 1; latent f ~ GP(m, k) with the physical trend
m(c) = kappa [xi - b - gamma g(c)] and an anisotropic squared-exponential kernel; shapes g (FINCHES reduced
temperature, charge-balance bell, ramps); trend and kernel parameters chosen on a grid by the closed-form
leave-one-out error plus the number of misclassified points (smooth=True: leave-one-out error only); region
f_hat > 0, boundary f_hat = 0; half-split AUROC.
Input: points c = (xi, c2) with xi = log10 protein (uM), outcomes y in {0, 1}, and for g_tau a table of FINCHES epsilon.
Not included: the FINCHES/CALVADOS epsilon calculation, batch runs over the 76 diagrams and plotting (experiment scripts).
"""
import csv
from types import SimpleNamespace

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit

KAPPAS = (0.6, 1.2)                                               # trend slope (latent units per decade of protein)
GAMMAS = {0.0: 0.06, 0.5: 0.03, 1.0: 0.0, 2.0: 0.03, 4.0: 0.06}   # amplitude gamma (decades) -> penalty towards gamma = 1
BETAS_RNA = (-1.0, -0.5, 0.0, 0.5, 1.0)                           # shift of the bell centre from charge balance (decades)
SIGMA_F2 = (0.3, 1.0)                                             # kernel signal variance
FAR = 1e3                                                         # "infinite" length scale: constant along that axis


# ---- epsilon table and shapes g(c, beta) in [0, 1] -------------------------------------------------------------
def load_eps_table(path, name, axis, ff="CALVADOS"):
    """(values, eps) of one FINCHES scan from a TSV with columns name, ff, axis, value, eps (more columns are ignored).
    Axis values: salt in M, pH, temperature in K."""
    with open(path) as fh:
        rows = [(float(r["value"]), float(r["eps"])) for r in csv.DictReader(fh, delimiter="\t")
                if (r["name"], r["ff"], r["axis"]) == (name, ff, axis)]
    if not rows:
        raise KeyError("no scan for %r / %r / %r in %s" % (name, ff, axis, path))
    v, e = np.array(sorted(rows)).T
    ok = np.isfinite(e)
    return v[ok], e[ok]


def eps_at(table, z, extrapolate=False):
    """Linear interpolation of epsilon (flat beyond the scan); extrapolate=True continues the linear fit (temperature)."""
    v, e = table
    z = np.asarray(z, float)
    out = np.interp(z, v, e)
    if extrapolate:
        out = np.where((z < v.min()) | (z > v.max()), np.polyval(np.polyfit(v, e, 1), z), out)
    return out


def g_tau(table, c2_range, c2_ref=None, temperature=False, to_table=lambda z: z):
    """Flory-Huggins reduced temperature tau = (T/T_ref) |eps_ref| / |eps(c2)|, normalised to [0, 1] over c2_range.
    T/T_ref = 1 unless c2 is temperature (deg C; the table is then in K). to_table maps c2 to the table variable
    (e.g. salt c2 = log10(1 + mM) -> M). c2_ref defaults to the middle of the axis."""
    ref = 0.5 * (c2_range[0] + c2_range[1]) if c2_ref is None else c2_ref
    if temperature:
        eps = lambda z: eps_at(table, np.asarray(z, float) + 273.15, True)
        tau = lambda z: (np.asarray(z, float) + 273.15) / (ref + 273.15) * abs(eps(ref)) / np.maximum(np.abs(eps(z)), 1e-3)
    else:
        eps = lambda z: eps_at(table, to_table(np.asarray(z, float)))
        tau = lambda z: abs(eps(ref)) / np.maximum(np.abs(eps(z)), 1e-3)
    t = tau(np.linspace(c2_range[0], c2_range[1], 400))
    lo, hi = float(t.min()), float(t.max())
    return lambda c, beta=0.0: np.clip((tau(np.asarray(c, float)[:, 1]) - lo) / ((hi - lo) or 1.0), -0.5, 1.5)


def g_rna(Z, n_nt, w=1.0):
    """Re-entrant bell 1 - exp[-((omega - omega0) / w)^2], omega = c2 - xi = log10([RNA]/[protein]),
    omega0 = log10(|Z| / n_nt) + beta (charge balance of protein charge Z and n_nt phosphates per RNA)."""
    w0 = np.log10(abs(Z) / n_nt)
    def g(c, beta=0.0):
        c = np.asarray(c, float)
        return 1.0 - np.exp(-(((c[:, 1] - c[:, 0]) - (w0 + beta)) / w) ** 2)
    return g


def g_ramp(c2_range, rising=True):
    """Salt screening (C_sat rises with log10(1 + salt): rising=True) or excluded volume (falls with crowder: rising=False)."""
    r = lambda c: np.clip((np.asarray(c, float)[:, 1] - c2_range[0]) / ((c2_range[1] - c2_range[0]) or 1.0), 0.0, 1.0)
    return lambda c, beta=0.0: r(c) if rising else 1.0 - r(c)


# ---- Gaussian process with physical trend ----------------------------------------------------------------------
def kern(A, B, lx, ly, s2):
    """Anisotropic squared-exponential kernel on axes scaled to [0, 1]; lx, ly are fractions of the axis range."""
    return s2 * np.exp(-0.5 * (((A[:, None, 0] - B[None, :, 0]) / lx) ** 2 + ((A[:, None, 1] - B[None, :, 1]) / ly) ** 2))


def default_extent(c, pad=0.08):
    """Axis limits (c1_lo, c1_hi, c2_lo, c2_hi): data range padded by 8 % (or pass the limits of a published panel)."""
    c = np.asarray(c, float)
    lo, hi = c.min(0), c.max(0)
    p = (hi - lo) * pad + 1e-6
    return lo[0] - p[0], hi[0] + p[0], lo[1] - p[1], hi[1] + p[1]


def fit_diagram(c, y, g=None, betas=(0.0,), ext=None, smooth=False, trend_only=False):
    """Fit f = kappa [xi - b - gamma g(c, beta)] + GP residual to the outcomes t = 2y - 1 of one diagram.

    g: shape from g_tau / g_rna / g_ramp; g=None gives the control without shape (gamma = 0, constant C_sat).
    betas: grid of the bell shift (BETAS_RNA for an RNA axis). ext: axis limits used for scaling the kernel.
    Selection minimises, over a grid, the closed-form LOO squared error + w_miss * (misclassified training points)
    + weak penalties towards gamma = 1, beta = 0 and b at the centre of the protein axis.
    smooth=True: the grid of the supplementary diagrams (longer kernels, more noise, no misclassification term).
    trend_only=True: no residual (diagrams with 3-5 points). One outcome only: no residual, trend placed 0.5/kappa
    beyond the points on the side of the missing outcome.
    Returns a namespace: predict(Q) -> f_hat at (m, 2) coordinates, residual (bool), params (selected values),
    loo_accuracy (closed-form leave-one-out sign accuracy), fit_accuracy (on the fitted points), ext."""
    c = np.asarray(c, float)
    y = np.asarray(y).astype(int)
    e0, e1, f0, f1 = default_extent(c) if ext is None else ext
    shaped = g is not None
    gamma_grid, betas = (GAMMAS, betas) if shaped else ({0.0: 0.0}, (0.0,))
    g = g if shaped else (lambda A, beta=0.0: np.zeros(len(A)))
    norm = lambda A: np.column_stack([(A[:, 0] - e0) / ((e1 - e0) or 1.0), (A[:, 1] - f0) / ((f1 - f0) or 1.0)])
    t, n, xi, Z = 2.0 * y - 1.0, len(y), c[:, 0], norm(c)
    trend = lambda A, b, gam, kap, beta: kap * (A[:, 0] - b - gam * g(A, beta))
    if len(np.unique(y)) < 2:                                    # single outcome: trend only, beyond the points
        kap, gam, beta = 0.6, float(shaped), 0.0
        gd = xi - gam * g(c, beta)
        b = float(gd.min() - 0.5 / kap if y[0] == 1 else gd.max() + 0.5 / kap)
        params, resid, loo_acc = dict(kappa=kap, gamma=gam, beta=beta, b=b), False, float("nan")
        pred = lambda Q: trend(np.asarray(Q, float), b, gam, kap, beta)
    else:
        ux, uy = (len(np.unique(np.round(Z[:, j], 2))) for j in (0, 1))
        if smooth:
            ells, noises, w_miss = (0.5, 1.0, 2.0, 4.0), (0.02, 0.1, 0.4, 1.0), 0.0   # length scales, noise variances, weight
        else:
            ells, noises, w_miss = (0.5, 1.0, 2.0), (0.02, 0.1, 0.4), 1.0
        lxs, lys = ells + ((FAR,) if uy <= 1 else ()), ells + ((FAR,) if ux <= 1 else ())   # 1-D slice: constant residual allowed
        hypers = [(lx, ly, s2, al) for lx in lxs for ly in lys if not (lx == FAR and ly == FAR) for s2 in SIGMA_F2 for al in noises]
        if trend_only:
            hypers = [(1.0, 1.0, 0.0, 1.0)]                      # zero kernel: the GP reduces to the trend
        bgrid, mid, best = np.linspace(e0 - 1.5, e1 + 1.5, 61), 0.5 * (e0 + e1), None
        for lx, ly, s2, al in hypers:
            K0 = kern(Z, Z, lx, ly, s2)
            Ki = np.linalg.inv(K0 + al * np.eye(n))
            dK = np.diag(Ki)
            for beta in betas:
                gd = g(c, beta)
                for gam, pen in gamma_grid.items():
                    for kap in KAPPAS:
                        M = kap * (xi[:, None] - bgrid[None, :] - gam * gd[:, None])   # trend at the points, one column per b
                        KiR = Ki @ (t[:, None] - M)
                        loo = KiR / dK[:, None]                  # LOO residual [K^-1 (t - m)]_i / [K^-1]_ii
                        miss = (np.sign(M + K0 @ KiR) != t[:, None]).sum(0)
                        err = np.mean(loo ** 2, 0) + w_miss * miss + pen + 0.02 * abs(beta) + 0.004 * np.abs(bgrid - mid)
                        j = int(np.argmin(err))
                        if best is None or err[j] < best[0] - 1e-9:
                            best = (float(err[j]), lx, ly, s2, al, beta, gam, kap, float(bgrid[j]))
        err, lx, ly, s2, al, beta, gam, kap, b = best
        K = kern(Z, Z, lx, ly, s2) + al * np.eye(n)
        mu = trend(c, b, gam, kap, beta)
        alpha = np.linalg.solve(K, t - mu)
        Ki = np.linalg.inv(K)
        loo_acc, resid = float(np.mean(np.sign(t - (Ki @ (t - mu)) / np.diag(Ki)) == t)), True
        params = dict(kappa=kap, gamma=gam, beta=beta, b=b, lx=lx, ly=ly, sigma_f2=s2, sigma_n2=al, loo_err=err)
        pred = lambda Q: trend(np.asarray(Q, float), b, gam, kap, beta) + kern(norm(np.asarray(Q, float)), Z, lx, ly, s2) @ alpha
    return SimpleNamespace(predict=pred, residual=resid, params=params, loo_accuracy=loo_acc,
                           fit_accuracy=float(np.mean(np.sign(pred(c)) == t)), ext=(e0, e1, f0, f1))


# ---- region, boundary, scoring ---------------------------------------------------------------------------------
def grid_field(model, n=100):
    """gx, gy, f_hat on an n x n grid over the diagram's axis limits; the estimated region is f_hat > 0."""
    e0, e1, f0, f1 = model.ext
    gx, gy = np.meshgrid(np.linspace(e0, e1, n), np.linspace(f0, f1, n))
    return gx, gy, model.predict(np.column_stack([gx.ravel(), gy.ravel()])).reshape(gx.shape)


def boundary(model, n=100):
    """Points of the contour f_hat = 0 (linear interpolation along grid edges), shape (m, 2); empty without a residual
    process (single outcome), where no boundary is drawn."""
    gx, gy, f = grid_field(model, n)
    if not model.residual:
        return np.empty((0, 2))
    pts = []
    for sl_a, sl_b in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :])):   # horizontal, vertical edges
        fa, fb = f[sl_a], f[sl_b]
        m = fa * fb < 0
        s = fa[m] / (fa[m] - fb[m])
        pts.append(np.column_stack([gx[sl_a][m] + s * (gx[sl_b][m] - gx[sl_a][m]), gy[sl_a][m] + s * (gy[sl_b][m] - gy[sl_a][m])]))
    return np.vstack(pts)


def surface(f):
    """Display transform of the latent function: 1/2 + 1/2 tanh(0.9 f)."""
    return 0.5 + 0.5 * np.tanh(0.9 * f)


def half_split_auroc(c, y, n_rep=10, **fit_kw):
    """Mean held-out AUROC: refit (including parameter selection) on a random half stratified by outcome, score the
    other half by the AUROC of f_hat; n_rep splits (seeds 0..n_rep-1). NaN if an outcome has fewer than 2 points.
    fit_kw as in fit_diagram; the axis limits are fixed from the whole diagram."""
    c, y = np.asarray(c, float), np.asarray(y).astype(int)
    if np.bincount(y, minlength=2).min() < 2:
        return float("nan")
    fit_kw.setdefault("ext", default_extent(c))
    scores = []
    for seed in range(n_rep):
        tr, te = next(StratifiedShuffleSplit(1, test_size=0.5, random_state=seed).split(c, y))
        if y[te].min() == y[te].max():
            continue
        scores.append(roc_auc_score(y[te], fit_diagram(c[tr], y[tr], **fit_kw).predict(c[te])))
    return float(np.mean(scores)) if scores else float("nan")
