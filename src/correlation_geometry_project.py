"""
Geometry of correlation, OLS regression, orthogonal regression and PCA
=======================================================================
Data: (A) simulated bivariate normal samples, (B) UCI Air Quality,
CO(GT) versus PT08.S1(CO).

What is in this version
-----------------------
1. Orthogonal trajectories of the density contours, with the ODE derived
   (see ODE_DERIVATION below) and solved numerically, checked against the
   closed-form solution and against the contours.
2. Every fitted line is a point plus a unit direction vector (class Line).
   Slopes are derived from the direction only when needed, so vertical and
   horizontal lines cause no trouble.
3. Zero covariance is handled through the direction vector and a sphericity
   test. The principal axis is only reported as identified when the two
   eigenvalues can be told apart.
4. Orthogonal regression (total least squares, equal error variances) and
   PC1 are the same line. The code builds it once and checks the claim
   numerically instead of reporting two "different" estimates.
5. Measurement-error statements are qualified: Deming regression is added
   and the slope is shown as a function of the assumed error-variance ratio.
6. Figures that show geometry (perpendicularity, ellipses, trajectories) use
   equal axis scaling.
7. Diagnostics: observed coverage of the density ellipses, Mahalanobis QQ
   plot, Mardia tests, OLS residual checks, residual autocorrelation.
8. One time-based sensitivity study: month by month r, OLS slope and PC1
   angle with moving-block bootstrap intervals.

Run:     python src/correlation_geometry_project.py   (from the repository root)
Output:  PNG files in ./figures, CSV files in ./tables
Needs:   numpy, pandas, scipy, matplotlib
Real data: put AirQualityUCI.csv next to this script, or let the script
           download it from the UCI repository.
"""

import io
import os
import urllib.request
import zipfile
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Ellipse
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar
from scipy.stats import chi2, norm, probplot, skew, kurtosis

FIG_DIR = "figures"
TAB_DIR = "tables"
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(TAB_DIR, exist_ok=True)

RNG = np.random.default_rng(2026)
PROBS = (0.50, 0.90, 0.99)          # density ellipse levels used in plots


# ============================================================================
# 0. A LINE IS A POINT PLUS A DIRECTION VECTOR
# ============================================================================
@dataclass(frozen=True)
class Line:
    """Line {point + t * direction}. direction is a unit vector with a fixed sign
    (first component positive, or second positive when the first is zero)."""
    point: np.ndarray
    direction: np.ndarray

    @staticmethod
    def through(point, direction):
        d = np.asarray(direction, float)
        nd = np.hypot(d[0], d[1])
        if nd == 0:
            raise ValueError("direction vector has zero length")
        d = d / nd
        if d[0] < -1e-12 or (abs(d[0]) <= 1e-12 and d[1] < 0):
            d = -d
        return Line(np.asarray(point, float), d)

    @property
    def normal(self):
        return np.array([-self.direction[1], self.direction[0]])

    @property
    def angle_deg(self):
        """Angle with the x-axis, in (-90, 90]."""
        return float(np.degrees(np.arctan2(self.direction[1], self.direction[0])))

    @property
    def is_vertical(self):
        return abs(self.direction[0]) < 1e-12

    @property
    def slope(self):
        """Derived quantity: inf for a vertical line."""
        return np.inf if self.is_vertical else float(self.direction[1] / self.direction[0])

    def y_at(self, x):
        x = np.asarray(x, float)
        if self.is_vertical:
            return np.full_like(x, np.nan)
        return self.point[1] + self.slope * (x - self.point[0])

    def perp_dist(self, x, y):
        """Signed perpendicular distance from (x, y) to the line."""
        return ((np.asarray(x, float) - self.point[0]) * self.normal[0]
                + (np.asarray(y, float) - self.point[1]) * self.normal[1])

    def foot(self, x, y):
        t = (x - self.point[0]) * self.direction[0] + (y - self.point[1]) * self.direction[1]
        return self.point[0] + t * self.direction[0], self.point[1] + t * self.direction[1]

    def endpoints(self, half_length):
        return (self.point - half_length * self.direction,
                self.point + half_length * self.direction)


def plot_line(ax, line, half_length, **kw):
    a, b = line.endpoints(half_length)
    ax.plot([a[0], b[0]], [a[1], b[1]], **kw)


# ============================================================================
# 1. ESTIMATION
# ============================================================================
def sorted_eigh(S):
    w, V = np.linalg.eigh(S)
    order = np.argsort(w)[::-1]
    return w[order], V[:, order]


def sphericity_pvalue(S, n):
    """Mauchly test of H0: lambda1 = lambda2 (covariance proportional to I), p = 2.
    Under H0 the principal axes are not identified."""
    W = np.linalg.det(S) / (np.trace(S) / 2.0) ** 2
    W = min(max(W, 1e-300), 1.0)
    stat = -(n - 2) * np.log(W)           # n - 1 - (2p^2 + p + 2)/(6p) = n - 2 for p = 2
    return float(chi2.sf(stat, df=2))


def summary_stats(x, y):
    """Means, SDs, r, OLS lines, PC1 (= orthogonal regression) and PC2, all as Lines."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n = len(x)
    xbar, ybar = x.mean(), y.mean()
    S = np.cov(x, y, ddof=1)
    sxx, syy, sxy = S[0, 0], S[1, 1], S[0, 1]
    sx, sy = np.sqrt(sxx), np.sqrt(syy)
    r = sxy / (sx * sy)
    c = np.array([xbar, ybar])

    lam, V = sorted_eigh(S)

    b1_yx = sxy / sxx                           # = r * sy / sx
    st = dict(
        n=n, xbar=xbar, ybar=ybar, sx=sx, sy=sy, r=r, S=S, centroid=c,
        b1_yx=b1_yx, b0_yx=ybar - b1_yx * xbar,
        ols_yx=Line.through(c, [sxx, sxy]),     # direction (1, sxy/sxx)
        ols_xy=Line.through(c, [sxy, syy]),     # x = xbar + (sxy/syy)(y - ybar)
        pc1=Line.through(c, V[:, 0]),
        pc2=Line.through(c, V[:, 1]),
        eigval=lam, eigvec=V,
    )
    st["orth"] = st["pc1"]                      # same line, see tls_equals_pc1()

    gap = lam[0] - lam[1]
    se_rad = np.sqrt(lam[0] * lam[1] / ((n - 1) * gap ** 2)) if gap > 0 else np.inf
    st["pc1_angle_deg"] = st["pc1"].angle_deg
    st["pc1_angle_se_deg"] = float(np.degrees(se_rad))
    st["p_sphericity"] = sphericity_pvalue(S, n)
    st["pc1_identified"] = st["p_sphericity"] < 0.05
    return st


def residual_sums(x, y, line):
    """(sum of squared vertical residuals, sum of squared perpendicular distances)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ssp = float(np.sum(line.perp_dist(x, y) ** 2))
    ssv = np.nan if line.is_vertical else float(np.sum((y - line.y_at(x)) ** 2))
    return ssv, ssp


def tls_equals_pc1(x, y):
    """Numerical check that the line minimising the sum of squared perpendicular
    distances is the first principal axis.

    SS_perp(theta) = sum ((z_i - zbar) . n(theta))^2 = (n-1) n(theta)' S n(theta),
    which is smallest when n(theta) is the eigenvector of the smallest eigenvalue,
    i.e. when the line direction is the eigenvector of the largest one.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    st = summary_stats(x, y)
    dx, dy = x - st["xbar"], y - st["ybar"]

    def ss_perp(theta):
        return np.sum((-np.sin(theta) * dx + np.cos(theta) * dy) ** 2)

    grid = np.linspace(-np.pi / 2, np.pi / 2, 3601)
    t0 = grid[np.argmin([ss_perp(t) for t in grid])]
    res = minimize_scalar(ss_perp, bounds=(t0 - 0.01, t0 + 0.01), method="bounded",
                          options={"xatol": 1e-12})
    theta_num = np.degrees(res.x)
    diff = (theta_num - st["pc1"].angle_deg + 90) % 180 - 90   # difference mod 180
    # closed-form slope as an independent third route
    sxx, syy, sxy = st["S"][0, 0], st["S"][1, 1], st["S"][0, 1]
    closed = (np.nan if abs(sxy) < 1e-14 else
              ((syy - sxx) + np.sqrt((syy - sxx) ** 2 + 4 * sxy ** 2)) / (2 * sxy))
    return dict(theta_numeric_deg=theta_num, theta_pc1_deg=st["pc1"].angle_deg,
                diff_deg=float(diff), slope_closed_form=closed, slope_pc1=st["pc1"].slope)


def deming_line(S, centroid, delta):
    """Deming regression. delta = Var(error in y) / Var(error in x), assumed known.
    delta = 1 gives orthogonal regression (PC1). delta -> inf gives OLS of y on x,
    delta -> 0 gives OLS of x on y."""
    sxx, syy, sxy = S[0, 0], S[1, 1], S[0, 1]
    a = syy - delta * sxx
    root = np.sqrt(a * a + 4 * delta * sxy * sxy)
    if abs(sxy) > 1e-12 * np.sqrt(sxx * syy):
        d = np.array([2 * sxy, a + root])
    else:                                        # zero covariance: axis-parallel line
        d = np.array([0.0, 1.0]) if a > 0 else np.array([1.0, 0.0])
    return Line.through(centroid, d)


# ============================================================================
# 2. DENSITY CONTOURS AND ORTHOGONAL TRAJECTORIES
# ============================================================================
ODE_DERIVATION = r"""
ORTHOGONAL TRAJECTORIES OF THE BIVARIATE-NORMAL DENSITY CONTOURS
-----------------------------------------------------------------
Let Z ~ N(mu, Sigma) and q(z) = (z - mu)' Sigma^{-1} (z - mu).
The density is f(z) = (2 pi)^{-1} |Sigma|^{-1/2} exp(-q/2), so the contour
f = c is the level set q = k, an ellipse.

Step 1. Slope of a contour.
  Along a contour dq = grad q . dz = 0, and grad q = 2 Sigma^{-1} (z - mu).
  Write P = Sigma^{-1} = [[p11, p12], [p12, p22]], a = x - mu_x, b = y - mu_y.
      dy/dx |contour = -(p11 a + p12 b) / (p12 a + p22 b).

Step 2. The orthogonal family.
  A curve is orthogonal to every contour where its slope is the negative
  reciprocal of the contour slope:
      dy/dx = (p12 a + p22 b) / (p11 a + p12 b).                      (ODE)
  With sigma_x, sigma_y, rho:
      dy/dx = (b/sigma_y^2 - rho a/(sigma_x sigma_y))
              / (a/sigma_x^2 - rho b/(sigma_x sigma_y)).
  As an autonomous system this is  dz/dt = -Sigma^{-1}(z - mu),  the path of
  steepest ascent of f. This system is what the code integrates (solve_ivp).

Step 3. Solution.
  Put u = V'(z - mu) with Sigma = V diag(l1, l2) V', l1 >= l2.
  Then du_i/dt = -u_i / l_i, so u_i(t) = u_i(0) exp(-t / l_i).
  Eliminating t:   exp(-t) = (u1/u1(0))^{l1} = (u2/u2(0))^{l2}, hence
      |u2| = C |u1|^{l1 / l2}.
  The code compares this closed form with the numerical solution.

Consequences.
  * Every trajectory ends at mu, tangent to PC1 (the exponent l1/l2 > 1 makes
    |u2| much smaller than |u1| near mu).
  * rho = 0 and sigma_x = sigma_y: l1 = l2, exponent 1, trajectories are the
    straight radial lines orthogonal to the circular contours.
  * |rho| -> 1: l1/l2 -> infinity. The trajectories run almost parallel to PC1
    for a long way and bend sharply near the contour.
  * Only the two principal axes are straight trajectories. The regression lines
    are not trajectories.
  * Setting the denominator of the contour slope to zero (vertical tangent)
    gives b = -(p12/p22) a = rho (sigma_y/sigma_x) a: the OLS line of y on x
    joins the points where the contours have vertical tangents. Horizontal
    tangents (numerator zero) give the OLS line of x on y.
"""


def draw_density_contours(ax, mu, S, probs=PROBS, color="tab:purple", lw=1.4, label=None):
    """Ellipses (z-mu)' S^{-1} (z-mu) = chi2_2(p): semi-axes sqrt(c * lambda_i)."""
    lam, V = sorted_eigh(S)
    angle = np.degrees(np.arctan2(V[1, 0], V[0, 0]))
    for i, p in enumerate(probs):
        c = chi2.ppf(p, df=2)
        ax.add_patch(Ellipse((mu[0], mu[1]), 2 * np.sqrt(c * lam[0]), 2 * np.sqrt(c * lam[1]),
                             angle=angle, fill=False, edgecolor=color, lw=lw,
                             label=label if i == 0 else None))


def draw_trajectories(ax, mu, Sigma, n_start=24, probs=PROBS, color="teal"):
    """Integrate dz/dt = -Sigma^{-1}(z - mu) from points on the outer ellipse and plot.
    Returns the exponent l1/l2 and two accuracy measures."""
    mu = np.asarray(mu, float)
    lam, V = sorted_eigh(Sigma)
    Sinv = np.linalg.inv(Sigma)
    levels = chi2.ppf(probs, df=2)
    c_out = levels[-1]
    t_end = 4.0 * lam[0]
    t_eval = np.concatenate([[0.0], np.geomspace(1e-4 * lam[1], t_end, 1500)])

    max_dev, max_err = 0.0, 0.0
    for phi in np.linspace(0, 2 * np.pi, n_start, endpoint=False) + np.pi / n_start:
        u0 = np.array([np.sqrt(c_out * lam[0]) * np.cos(phi),
                       np.sqrt(c_out * lam[1]) * np.sin(phi)])
        z0 = mu + V @ u0
        sol = solve_ivp(lambda t, z: -Sinv @ (z - mu), (0, t_end), z0, t_eval=t_eval,
                        method="LSODA", rtol=1e-10, atol=1e-13)
        path = sol.y.T
        closed = (mu[:, None] + V @ (u0[:, None] * np.exp(-t_eval[None, :] / lam[:, None]))).T
        max_err = max(max_err, float(np.max(np.abs(path - closed))))

        # orthogonality: angle between trajectory and contour where they cross
        dz = path - mu
        q = np.einsum("ij,jk,ik->i", dz, Sinv, dz)
        for k in levels:
            hit = np.where((q[:-1] >= k) & (q[1:] < k))[0]
            if len(hit) == 0:
                continue
            j = hit[0]
            f = (q[j] - k) / (q[j] - q[j + 1])
            pt = path[j] + f * (path[j + 1] - path[j])
            g = Sinv @ (pt - mu)
            tang_contour = np.array([-g[1], g[0]])
            tang_path = path[j + 1] - path[j]
            cosang = abs(tang_path @ tang_contour) / (np.linalg.norm(tang_path)
                                                      * np.linalg.norm(tang_contour))
            ang = np.degrees(np.arccos(np.clip(cosang, 0, 1)))
            max_dev = max(max_dev, abs(90.0 - ang))
        ax.plot(path[:, 0], path[:, 1], color=color, lw=0.9)

    draw_density_contours(ax, mu, Sigma, probs)
    for k, ls in enumerate(["-", "--"]):                 # principal axes: straight trajectories
        L = 1.2 * np.sqrt(c_out * lam[k])
        ax.plot([mu[0] - L * V[0, k], mu[0] + L * V[0, k]],
                [mu[1] - L * V[1, k], mu[1] + L * V[1, k]], color="black", lw=1.2, ls=ls)
    h = 1.15 * np.sqrt(c_out * max(Sigma[0, 0], Sigma[1, 1]))
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(mu[0] - h, mu[0] + h)
    ax.set_ylim(mu[1] - h, mu[1] + h)
    ax.set_autoscale_on(False)
    return dict(exponent=lam[0] / lam[1], max_dev_from_90_deg=max_dev, max_ode_vs_closed=max_err)


def trajectory_grid(rhos=(-0.9, -0.5, 0.0, 0.5, 0.9), sd=(1.0, 1.0)):
    fig, axes = plt.subplots(1, len(rhos), figsize=(4 * len(rhos), 4.4))
    rows = []
    for ax, rho in zip(axes, rhos):
        Sigma = np.array([[sd[0] ** 2, rho * sd[0] * sd[1]], [rho * sd[0] * sd[1], sd[1] ** 2]])
        info = draw_trajectories(ax, np.zeros(2), Sigma)
        ax.set_title(fr"$\rho={rho}$, exponent $\lambda_1/\lambda_2={info['exponent']:.1f}$")
        ax.grid(alpha=0.2)
        rows.append(dict(rho=rho, **info))
    fig.suptitle("Density contours (purple), orthogonal trajectories (teal), principal axes (black)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "trajectories_grid.png"), dpi=200)
    plt.close(fig)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(TAB_DIR, "trajectory_checks.csv"), index=False)
    return out


def trajectory_plot_data(x, y, title, xlabel, ylabel, fname):
    """Trajectories for a fitted bivariate normal (sample mean and covariance)."""
    st = summary_stats(x, y)
    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    ax.scatter(x, y, s=8, alpha=0.25, color="grey")
    info = draw_trajectories(ax, st["centroid"], st["S"])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(f"{title}\nexponent $\\lambda_1/\\lambda_2 = {info['exponent']:.1f}$")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, fname), dpi=200)
    plt.close(fig)
    return info


# ============================================================================
# 3. THE COMBINED GEOMETRY PLOT (equal aspect)
# ============================================================================
def geometry_plot(x, y, title, xlabel, ylabel, fname, show_residuals=True, n_resid=15,
                  equal_aspect=True, show_x_on_y=True):
    """Scatter, OLS lines, density contours, eigenvectors, orthogonal line (= PC1)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    st = summary_stats(x, y)
    c = st["centroid"]

    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    padx, pady = 0.08 * np.ptp(x), 0.08 * np.ptp(y)
    xlim = (x.min() - padx, x.max() + padx)
    ylim = (y.min() - pady, y.max() + pady)
    if equal_aspect:                 # same span on both axes, so 1 unit looks the same in x and y
        h = max(xlim[1] - xlim[0], ylim[1] - ylim[0]) / 2
        cx, cy = sum(xlim) / 2, sum(ylim) / 2
        xlim, ylim = (cx - h, cx + h), (cy - h, cy + h)
        ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_autoscale_on(False)
    half = 5 * max(np.ptp(x), np.ptp(y))

    ax.scatter(x, y, s=10, alpha=0.35, color="grey", label="Data")
    draw_density_contours(ax, c, st["S"], label="Density contours (50%, 90%, 99%)")
    plot_line(ax, st["ols_yx"], half, color="tab:red", lw=2.2,
              label=f"OLS y on x, slope {st['b1_yx']:.3f}")
    if show_x_on_y:
        plot_line(ax, st["ols_xy"], half, color="tab:orange", lw=1.6, ls="--", label="OLS x on y")

    if st["pc1_identified"]:
        plot_line(ax, st["orth"], half, color="tab:green", lw=2.2, ls="-.",
                  label=f"Orthogonal regression = PC1, angle {st['pc1_angle_deg']:.1f}°")
        for k, (col, nm) in enumerate([("black", "PC1"), ("tab:blue", "PC2")]):
            v = st["eigvec"][:, k] * 2 * np.sqrt(st["eigval"][k])
            ax.annotate("", xy=(c[0] + v[0], c[1] + v[1]), xytext=(c[0], c[1]),
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=2.4))
            ax.plot([], [], color=col, lw=2.4, label=f"{nm}, $\\lambda={st['eigval'][k]:.3g}$")
        if show_residuals:
            idx = RNG.choice(len(x), size=min(n_resid, len(x)), replace=False)
            for i in idx:
                ax.plot([x[i], x[i]], [y[i], float(st["ols_yx"].y_at(x[i]))],
                        color="tab:red", lw=0.8, alpha=0.7)
                fx, fy = st["orth"].foot(x[i], y[i])
                ax.plot([x[i], fx], [y[i], fy], color="tab:green", lw=0.8, alpha=0.7)
    else:
        ax.text(0.03, 0.97, "PC1 not identified\n(eigenvalues indistinguishable)",
                transform=ax.transAxes, va="top", fontsize=9,
                bbox=dict(boxstyle="round", fc="white", ec="grey"))

    ax.plot(c[0], c[1], "k*", ms=13, label=r"Centroid $(\bar x,\bar y)$")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(f"{title}\n$r = {st['r']:.3f}$, $n = {st['n']}$, "
                 f"PC1 angle = {st['pc1_angle_deg']:.1f}° ± {st['pc1_angle_se_deg']:.1f}°")
    ax.legend(fontsize=7.5, loc="best")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, fname), dpi=200)
    plt.close(fig)
    return st


# ============================================================================
# 4. DIAGNOSTICS AND ELLIPSE COVERAGE
# ============================================================================
def mahalanobis_sq(x, y):
    Z = np.column_stack([x, y])
    dz = Z - Z.mean(0)
    Sinv = np.linalg.inv(np.cov(Z.T, ddof=1))
    return np.einsum("ij,jk,ik->i", dz, Sinv, dz)


def coverage_table(x, y, label, levels=(0.50, 0.80, 0.90, 0.95, 0.99)):
    """Observed share of points inside the nominal-p density ellipse. If the data were
    bivariate normal this share would be close to p."""
    d2 = mahalanobis_sq(x, y)
    n = len(d2)
    rows = []
    for p in levels:
        obs = float(np.mean(d2 <= chi2.ppf(p, df=2)))
        se = np.sqrt(p * (1 - p) / n)
        rows.append(dict(dataset=label, nominal=p, observed=obs, diff=obs - p,
                         binomial_se=se, outside_95_band=bool(abs(obs - p) > 1.96 * se)))
    return pd.DataFrame(rows)


def mardia_tests(x, y):
    """Mardia skewness and kurtosis tests of bivariate normality (p = 2)."""
    Z = np.column_stack([x, y])
    n = len(Z)
    Zc = Z - Z.mean(0)
    Sinv = np.linalg.inv(Zc.T @ Zc / n)
    d2 = np.einsum("ij,jk,ik->i", Zc, Sinv, Zc)
    b2 = float(np.mean(d2 ** 2))
    A = Zc @ Sinv
    tot = 0.0
    for s in range(0, n, 1000):                      # blocks keep memory small
        tot += float(np.sum((A[s:s + 1000] @ Zc.T) ** 3))
    b1 = tot / n ** 2
    p_skew = float(chi2.sf(n * b1 / 6.0, df=4))
    z_kurt = (b2 - 8.0) / np.sqrt(64.0 / n)
    p_kurt = float(2 * norm.sf(abs(z_kurt)))
    return dict(mardia_skew=b1, mardia_skew_p=p_skew, mardia_kurt=b2, mardia_kurt_p=p_kurt)


def breusch_pagan(x, e):
    """Koenker form: n R^2 from regressing e^2 on x, chi-square with 1 df."""
    e2 = e ** 2
    X = np.column_stack([np.ones_like(x), x])
    beta, *_ = np.linalg.lstsq(X, e2, rcond=None)
    r2 = 1 - np.sum((e2 - X @ beta) ** 2) / np.sum((e2 - e2.mean()) ** 2)
    return float(chi2.sf(len(x) * r2, df=1))


def diagnostics(x, y, label, fname):
    """Four-panel check of the bivariate normal model and the OLS fit."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n = len(x)
    st = summary_stats(x, y)
    fitted = float(st["b0_yx"]) + st["b1_yx"] * x
    e = y - fitted
    d2 = np.sort(mahalanobis_sq(x, y))
    q_theory = chi2.ppf((np.arange(1, n + 1) - 0.5) / n, df=2)

    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    ax = axes[0, 0]
    ax.scatter(q_theory, d2, s=6, alpha=0.5)
    m = max(q_theory.max(), d2.max())
    ax.plot([0, m], [0, m], "r-", lw=1)
    ax.set_xlabel(r"$\chi^2_2$ quantiles")
    ax.set_ylabel("Ordered squared Mahalanobis distance")
    ax.set_title("Mahalanobis QQ plot")

    ax = axes[0, 1]
    grid = np.linspace(0.01, 0.99, 99)
    obs = [np.mean(d2 <= chi2.ppf(p, 2)) for p in grid]
    ax.plot(grid, obs, lw=2, label="Observed")
    ax.plot([0, 1], [0, 1], "r--", lw=1, label="Nominal")
    se = np.sqrt(grid * (1 - grid) / n)
    ax.fill_between(grid, grid - 1.96 * se, grid + 1.96 * se, color="red", alpha=0.12,
                    label="95% binomial band")
    ax.set_xlabel("Nominal ellipse probability")
    ax.set_ylabel("Observed share inside")
    ax.set_title("Ellipse coverage")
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    ax.scatter(fitted, e, s=6, alpha=0.35)
    ax.axhline(0, color="r", lw=1)
    ax.set_xlabel("Fitted y (OLS y on x)")
    ax.set_ylabel("Residual")
    ax.set_title("Residuals against fitted")

    ax = axes[1, 1]
    probplot(e, dist="norm", plot=ax)
    ax.set_title("Normal QQ plot of OLS residuals")

    fig.suptitle(label)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, fname), dpi=170)
    plt.close(fig)

    lag1 = float(np.corrcoef(e[:-1], e[1:])[0, 1])
    out = dict(dataset=label, n=n, skew_x=float(skew(x)), skew_y=float(skew(y)),
               exkurt_x=float(kurtosis(x)), exkurt_y=float(kurtosis(y)),
               bp_p=breusch_pagan(x, e), resid_lag1_autocorr=lag1,
               durbin_watson=float(np.sum(np.diff(e) ** 2) / np.sum(e ** 2)))
    out.update(mardia_tests(x, y))
    return out


# ============================================================================
# 5. PART A: SIMULATION
# ============================================================================
def simulate_bvn(rho, n=500, mu=(0.0, 0.0), sd=(1.0, 1.0)):
    cov = np.array([[sd[0] ** 2, rho * sd[0] * sd[1]], [rho * sd[0] * sd[1], sd[1] ** 2]])
    z = RNG.multivariate_normal(mu, cov, size=n)
    return z[:, 0], z[:, 1]


def run_simulation(rhos=(-0.9, -0.5, 0.0, 0.5, 0.9), n=500, mu=(0.0, 0.0), sd=(1.0, 2.0)):
    rows, diag_rows, cov_tabs = [], [], []
    for rho in rhos:
        x, y = simulate_bvn(rho, n, mu, sd)
        tag = f"{rho:+.1f}".replace("+", "p").replace("-", "m")
        st = geometry_plot(x, y,
                           title=fr"Simulated bivariate normal, $\rho={rho}$, $\sigma=({sd[0]},{sd[1]})$",
                           xlabel="X", ylabel="Y", fname=f"sim_rho_{tag}.png")
        chk = tls_equals_pc1(x, y)
        rows.append(dict(rho_true=rho, n=n, xbar=st["xbar"], ybar=st["ybar"],
                         s_x=st["sx"], s_y=st["sy"], r=st["r"],
                         beta1_OLS=st["b1_yx"],
                         beta1_check_r_sy_over_sx=st["r"] * st["sy"] / st["sx"],
                         PC1_angle_deg=st["pc1_angle_deg"],
                         PC1_angle_se_deg=st["pc1_angle_se_deg"],
                         PC1_slope_derived=st["pc1"].slope,
                         p_sphericity=st["p_sphericity"],
                         TLS_minus_PC1_deg=chk["diff_deg"],
                         lambda1=st["eigval"][0], lambda2=st["eigval"][1]))
        diag_rows.append(diagnostics(x, y, f"Simulation rho = {rho}", f"diag_sim_{tag}.png"))
        cov_tabs.append(coverage_table(x, y, f"sim rho={rho}"))
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(TAB_DIR, "simulation_estimates.csv"), index=False)
    pd.DataFrame(diag_rows).to_csv(os.path.join(TAB_DIR, "simulation_diagnostics.csv"), index=False)
    cov = pd.concat(cov_tabs, ignore_index=True)
    cov.to_csv(os.path.join(TAB_DIR, "simulation_coverage.csv"), index=False)
    return table, pd.DataFrame(diag_rows), cov


def grid_of_simulations(rhos=(-0.9, -0.5, 0.0, 0.5, 0.9), n=400, sd=(1.0, 1.0)):
    """1 x 5 panel, unit variances, equal axes, so the principal axes are visibly perpendicular."""
    fig, axes = plt.subplots(1, len(rhos), figsize=(4 * len(rhos), 4.4))
    for ax, rho in zip(axes, rhos):
        x, y = simulate_bvn(rho, n, sd=sd)
        st = summary_stats(x, y)
        ax.set_xlim(-4, 4)
        ax.set_ylim(-4, 4)
        ax.set_autoscale_on(False)
        ax.set_aspect("equal", adjustable="box")
        ax.scatter(x, y, s=6, alpha=0.3, color="grey")
        draw_density_contours(ax, st["centroid"], st["S"])
        plot_line(ax, st["ols_yx"], 12, color="tab:red", lw=1.8)
        if st["pc1_identified"]:
            plot_line(ax, st["orth"], 12, color="tab:green", lw=1.8, ls="-.")
            for k, col in enumerate(["black", "tab:blue"]):
                v = st["eigvec"][:, k] * 2 * np.sqrt(st["eigval"][k])
                ax.annotate("", xy=(st["xbar"] + v[0], st["ybar"] + v[1]),
                            xytext=(st["xbar"], st["ybar"]),
                            arrowprops=dict(arrowstyle="-|>", color=col, lw=2))
            note = f"PC1 {st['pc1_angle_deg']:.0f}°"
        else:
            note = "PC1 not identified"
        ax.set_title(fr"$\rho={rho}$, $r={st['r']:.2f}$" + "\n" + note
                     + f" (sphericity p={st['p_sphericity']:.2f})", fontsize=9)
        ax.grid(alpha=0.2)
    axes[0].plot([], [], color="tab:red", label="OLS y on x")
    axes[0].plot([], [], color="tab:green", ls="-.", label="Orthogonal = PC1")
    axes[0].legend(fontsize=8, loc="lower right")
    fig.suptitle("Correlation, contours, OLS and principal axes (unit variances, equal axes)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "sim_grid_all_rho.png"), dpi=200)
    plt.close(fig)


def regression_to_the_mean_demo(rho=0.5, n=500):
    x, y = simulate_bvn(rho, n)
    st = summary_stats(x, y)
    print(f"\n[Regression toward the mean, rho={rho}, unit variances]  "
          f"OLS slope={st['b1_yx']:.3f}, PC1 (= orthogonal) slope={st['pc1'].slope:.3f}")


# ============================================================================
# 6. PART B: REAL DATA
# ============================================================================
UCI_URL = "https://archive.ics.uci.edu/static/public/360/air+quality.zip"


def load_air_quality(path="AirQualityUCI.csv"):
    """UCI Air Quality. Missing values are coded -200. Adds a datetime column."""
    if not os.path.exists(path) and os.path.exists(os.path.join("data", path)):
        path = os.path.join("data", path)
    if os.path.exists(path):
        raw = pd.read_csv(path, sep=";", decimal=",")
    else:
        print("Local CSV not found, downloading from UCI ...")
        with urllib.request.urlopen(UCI_URL, timeout=60) as resp:
            zf = zipfile.ZipFile(io.BytesIO(resp.read()))
        with zf.open("AirQualityUCI.csv") as f:
            raw = pd.read_csv(f, sep=";", decimal=",")
    raw = raw.dropna(axis=1, how="all").dropna(axis=0, how="all")
    raw = raw.replace(-200, np.nan)
    ts = pd.to_datetime(raw["Date"].astype(str) + " " + raw["Time"].astype(str).str.replace(".", ":", regex=False),
                        format="%d/%m/%Y %H:%M:%S", errors="coerce")
    raw.insert(0, "datetime", ts)
    return raw.dropna(subset=["datetime"]).sort_values("datetime").reset_index(drop=True)


def deming_sensitivity_plot(x, y, fname, ylabel):
    """Slope against the assumed error-variance ratio. Shows that an 'orthogonal' slope
    depends on an assumption the data cannot check."""
    st = summary_stats(x, y)
    base = st["sy"] ** 2 / st["sx"] ** 2             # ratio implied by standardising both variables
    mult = np.geomspace(1 / 100, 100, 241)
    slopes = np.array([deming_line(st["S"], st["centroid"], base * m).slope for m in mult])
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.semilogx(mult, slopes, lw=2, color="tab:green", label="Deming slope")
    ax.axhline(st["ols_yx"].slope, color="tab:red", ls="--", label="OLS y on x (error only in y)")
    ax.axhline(st["ols_xy"].slope, color="tab:orange", ls="--", label="OLS x on y (error only in x)")
    ax.axvline(1, color="k", lw=1, ls=":", label=r"standardised TLS, $\delta=s_y^2/s_x^2$")
    ax.set_xlabel(r"assumed $\delta$ (error variance of y / error variance of x), relative to $s_y^2/s_x^2$")
    ax.set_ylabel(ylabel)
    ax.set_title("The fitted slope depends on the assumed error-variance ratio")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, fname), dpi=200)
    plt.close(fig)
    return pd.DataFrame(dict(delta_relative=mult[::40], slope=slopes[::40]))


# ----- time-based sensitivity ----------------------------------------------
def moment_stats(X, Y, gx, gy):
    """X, Y have shape (B, m). Returns r, OLS slope in raw units, and the PC1 angle in
    degrees after standardising with the full-sample SDs gx, gy."""
    xc = X - X.mean(1, keepdims=True)
    yc = Y - Y.mean(1, keepdims=True)
    sxx, syy, sxy = (xc ** 2).mean(1), (yc ** 2).mean(1), (xc * yc).mean(1)
    r = sxy / np.sqrt(sxx * syy)
    b = sxy / sxx
    theta = 0.5 * np.degrees(np.arctan2(2 * sxy / (gx * gy), sxx / gx ** 2 - syy / gy ** 2))
    return r, b, theta


def block_bootstrap(x, y, gx, gy, B=1000, L=24):
    """Moving-block bootstrap (blocks of L consecutive hours) percentile intervals."""
    m = len(x)
    nb = int(np.ceil(m / L))
    starts = RNG.integers(0, m - L + 1, size=(B, nb))
    idx = (starts[:, :, None] + np.arange(L)[None, None, :]).reshape(B, -1)[:, :m]
    boot = moment_stats(x[idx], y[idx], gx, gy)
    return [np.percentile(v, [2.5, 97.5]) for v in boot]


def monthly_sensitivity(d, min_n=150):
    """How stable are r, the OLS slope and the PC1 angle from month to month?"""
    x_all, y_all = d["PT08"].to_numpy(), d["CO"].to_numpy()
    gx, gy = x_all.std(), y_all.std()
    full = [float(v[0]) for v in moment_stats(x_all[None, :], y_all[None, :], gx, gy)]
    rows = []
    for per, g in d.groupby(d["datetime"].dt.to_period("M")):
        if len(g) < min_n:
            continue
        x, y = g["PT08"].to_numpy(), g["CO"].to_numpy()
        est = [float(v[0]) for v in moment_stats(x[None, :], y[None, :], gx, gy)]
        ci = block_bootstrap(x, y, gx, gy)
        rows.append(dict(month=str(per), n=len(g),
                         r=est[0], r_lo=ci[0][0], r_hi=ci[0][1],
                         ols_slope=est[1], slope_lo=ci[1][0], slope_hi=ci[1][1],
                         pc1_angle=est[2], angle_lo=ci[2][0], angle_hi=ci[2][1]))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(TAB_DIR, "monthly_sensitivity.csv"), index=False)

    fig, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True)
    spec = [("r", "r_lo", "r_hi", "Correlation r", full[0]),
            ("ols_slope", "slope_lo", "slope_hi", "OLS slope (mg/m$^3$ per sensor unit)", full[1]),
            ("pc1_angle", "angle_lo", "angle_hi", "PC1 angle (deg), globally standardised", full[2])]
    pos = np.arange(len(t))
    for ax, (v, lo, hi, lab, ref) in zip(axes, spec):
        ax.errorbar(pos, t[v], yerr=[t[v] - t[lo], t[hi] - t[v]], fmt="o", capsize=3)
        ax.axhline(ref, color="r", ls="--", lw=1, label="Full sample")
        ax.set_ylabel(lab)
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=8)
    axes[-1].set_xticks(pos)
    axes[-1].set_xticklabels(t["month"], rotation=45)
    fig.suptitle("Month-by-month stability (95% moving-block bootstrap, 24-hour blocks)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "real_monthly_sensitivity.png"), dpi=200)
    plt.close(fig)
    return t


def run_real_data():
    df = load_air_quality()
    d = df[["datetime", "CO(GT)", "PT08.S1(CO)"]].dropna().rename(
        columns={"CO(GT)": "CO", "PT08.S1(CO)": "PT08"}).reset_index(drop=True)
    print(f"\n[Real data] usable hourly records: {len(d)} of {len(df)}")
    x, y = d["PT08"].to_numpy(), d["CO"].to_numpy()

    # raw units: axes are not comparable, so perpendicularity is not meaningful here
    st_raw = geometry_plot(x, y, "UCI Air Quality, raw units (unequal axes: perpendicularity not to scale)",
                           "PT08.S1(CO) sensor response", "CO(GT) [mg/m$^3$]",
                           "real_raw.png", n_resid=25, equal_aspect=False)
    # standardised: equal axes, geometry is meaningful
    xs = (x - x.mean()) / x.std(ddof=1)
    ys = (y - y.mean()) / y.std(ddof=1)
    st_std = geometry_plot(xs, ys, "UCI Air Quality, standardised (z-scores)",
                           "z(PT08.S1(CO))", "z(CO(GT))", "real_standardised.png", n_resid=25)
    # log-log, then standardised
    m = (x > 0) & (y > 0)
    lx, ly = np.log(x[m]), np.log(y[m])
    lxs, lys = (lx - lx.mean()) / lx.std(ddof=1), (ly - ly.mean()) / ly.std(ddof=1)
    geometry_plot(lxs, lys, "UCI Air Quality, log scale then standardised",
                  "z(log PT08.S1(CO))", "z(log CO(GT))", "real_loglog.png", n_resid=25)

    # orthogonal trajectories of the fitted normal contours (standardised data)
    traj = trajectory_plot_data(xs, ys, "Orthogonal trajectories, fitted bivariate normal",
                                "z(PT08.S1(CO))", "z(CO(GT))", "real_trajectories.png")
    print("[Trajectories, real data] ", {k: round(float(v), 6) for k, v in traj.items()})

    # diagnostics and coverage
    diag = pd.DataFrame([
        diagnostics(x, y, "UCI: raw variables", "diag_real_raw.png"),
        diagnostics(lx, ly, "UCI: log variables", "diag_real_log.png"),
    ])
    diag.to_csv(os.path.join(TAB_DIR, "real_diagnostics.csv"), index=False)
    cov = pd.concat([coverage_table(x, y, "raw"), coverage_table(lx, ly, "log")], ignore_index=True)
    cov.to_csv(os.path.join(TAB_DIR, "real_coverage.csv"), index=False)

    # marginals
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, v, nm in zip(axes, [x, y], ["PT08.S1(CO)", "CO(GT)"]):
        ax.hist(v, bins=40, color="steelblue", alpha=0.8)
        ax.set_title(f"Histogram of {nm}")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "real_marginals.png"), dpi=200)
    plt.close(fig)

    # orthogonal = PC1 check on the real data
    chk = tls_equals_pc1(xs, ys)
    print(f"[TLS = PC1 check, standardised] numeric minimiser {chk['theta_numeric_deg']:.6f} deg, "
          f"PC1 {chk['theta_pc1_deg']:.6f} deg, difference {chk['diff_deg']:.2e} deg")

    # estimates table
    rows = []
    for name, st, xx, yy in [("raw", st_raw, x, y), ("standardised", st_std, xs, ys)]:
        ssv_ols, ssp_ols = residual_sums(xx, yy, st["ols_yx"])
        ssv_or, ssp_or = residual_sums(xx, yy, st["orth"])
        rows.append(dict(scale=name, n=st["n"], xbar=st["xbar"], ybar=st["ybar"],
                         s_x=st["sx"], s_y=st["sy"], r=st["r"], beta1_OLS=st["b1_yx"],
                         PC1_angle_deg=st["pc1_angle_deg"], PC1_angle_se_deg=st["pc1_angle_se_deg"],
                         p_sphericity=st["p_sphericity"],
                         SS_vertical_OLS=ssv_ols, SS_vertical_orth=ssv_or,
                         SS_perp_OLS=ssp_ols, SS_perp_orth=ssp_or))
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(TAB_DIR, "real_data_estimates.csv"), index=False)

    dem = deming_sensitivity_plot(x, y, "real_deming_sensitivity.png",
                                  "slope of CO on sensor (mg/m$^3$ per unit)")
    monthly = monthly_sensitivity(d)
    return table, diag, cov, dem, monthly


# ============================================================================
# 7. TEXT
# ============================================================================
EXPLANATION = r"""
INTERPRETATION AND LIMITS
-------------------------
OLS (y on x) minimises the sum of squared VERTICAL residuals. Its slope is
r s_y / s_x. Regressing x on y gives a different line. Both pass through the
centroid, and the angle between them closes as |r| approaches 1.

Orthogonal regression (total least squares) minimises the sum of squared
PERPENDICULAR distances. For centred data this sum equals (n-1)(tr S - v'Sv)
for a unit direction v, so the minimiser is the eigenvector of the largest
eigenvalue of S. Orthogonal regression and the first principal axis (PC1) are
therefore one line, not two estimates that happen to agree. The code builds it
once and checks the equality numerically. The closed-form slope
[(s_y^2 - s_x^2) + sqrt((s_y^2 - s_x^2)^2 + 4 s_xy^2)] / (2 s_xy) is the same
quantity written as a slope, and fails when s_xy = 0.

Zero covariance. If s_xy = 0 and s_x != s_y, PC1 is the axis of the larger
variance (horizontal or vertical) and is well defined; only its slope is 0 or
infinite. If s_xy = 0 and s_x = s_y the contours are circles and PC1 is not
identified. The code reports the PC1 angle with an asymptotic standard error
and a sphericity test, and draws the principal axes only when the eigenvalues
can be separated.

Density contours. (z - mu)' S^{-1} (z - mu) = c are ellipses centred at the mean,
with axes along the eigenvectors and half-lengths sqrt(c lambda_i). Their
orthogonal trajectories are derived in ODE_DERIVATION.

What the measurement-error argument does and does not give.
  * Orthogonal regression is the maximum-likelihood fit of a straight-line
    errors-in-variables model when the errors in x and y are independent,
    normal, and have EQUAL variance (after rescaling by a known ratio, this is
    Deming regression). With an unknown ratio the slope is not identified from
    means and covariances alone.
  * Standardising both variables does not remove this assumption. It silently
    sets the error-variance ratio to s_y^2 / s_x^2, and the 45 degree slope
    that results carries no information about the data.
  * PC1 is a description of the observed cloud whatever the error structure.
  * For predicting y from x with the same measurement process, OLS remains the
    appropriate fit even when x contains error.
  * In the Air Quality data the sensor response PT08.S1(CO) is affected by
    temperature, humidity, other gases and drift, and the reference analyser
    CO(GT) has its own error. These are not simple independent measurement
    errors, and no replicate measurements exist to estimate their sizes.
  * The Deming sensitivity figure shows the slope as a function of the assumed
    ratio.

Geometry figures use equal axis scaling so that perpendicular distances look
perpendicular. The raw-unit figure for the real data cannot do this because
CO (mg/m^3) and the sensor response have different units.
"""


# ============================================================================
# MAIN
# ============================================================================
if __name__ == "__main__":
    pd.set_option("display.width", 220, "display.max_columns", 40)

    print("=" * 72, "\nPART A: SIMULATION\n", "=" * 72, sep="")
    sim_table, sim_diag, sim_cov = run_simulation()
    print(sim_table.round(4).to_string(index=False))
    print("\nDiagnostics (simulation):")
    print(sim_diag.round(4).to_string(index=False))
    print("\nEllipse coverage (simulation):")
    print(sim_cov.round(4).to_string(index=False))
    grid_of_simulations()
    regression_to_the_mean_demo()

    print("\n", "=" * 72, "\nORTHOGONAL TRAJECTORIES\n", "=" * 72, sep="")
    print(ODE_DERIVATION)
    print(trajectory_grid().to_string(index=False, float_format=lambda v: f"{v:.3g}"))

    print("\n", "=" * 72, "\nPART B: REAL DATA (UCI Air Quality)\n", "=" * 72, sep="")
    try:
        est, dg, cv, dem, monthly = run_real_data()
        print(est.round(4).T.to_string())
        print("\nDiagnostics (real data):")
        print(dg.round(4).T.to_string())
        print("\nEllipse coverage (real data):")
        print(cv.round(4).to_string(index=False))
        print("\nDeming slope at selected error-variance ratios:")
        print(dem.round(6).to_string(index=False))
        print("\nMonthly sensitivity:")
        print(monthly.round(3).to_string(index=False))
    except Exception as e:
        print("Could not run the real-data part:", repr(e))
        print("Download AirQualityUCI.csv from the UCI repository and place it next to this script.")

    print(EXPLANATION)
    print(f"Figures saved in ./{FIG_DIR}, tables in ./{TAB_DIR}")
