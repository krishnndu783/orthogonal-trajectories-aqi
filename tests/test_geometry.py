"""Checks of the formulas against the five-point worked example and exact identities."""
import matplotlib.pyplot as plt
import numpy as np

import correlation_geometry_project as m

X = np.array([1, 2, 3, 4, 5.0])
Y = np.array([1, 3, 2, 6, 8.0])


def test_five_point_example_moments():
    st = m.summary_stats(X, Y)
    assert np.allclose(st["S"], [[2.5, 4.25], [4.25, 8.5]])
    assert np.isclose(st["r"], 4.25 / np.sqrt(2.5 * 8.5))


def test_ols_slope_is_r_sy_over_sx():
    st = m.summary_stats(X, Y)
    assert np.isclose(st["b1_yx"], 1.7)
    assert np.isclose(st["b1_yx"], st["r"] * st["sy"] / st["sx"])
    assert np.isclose(st["ols_xy"].slope, 2.0)           # slope of the x-on-y line in the x-y plane


def test_orthogonal_regression_is_pc1():
    chk = m.tls_equals_pc1(X, Y)
    assert abs(chk["diff_deg"]) < 1e-5
    assert np.isclose(chk["slope_pc1"], chk["slope_closed_form"])
    assert np.isclose(chk["slope_pc1"], 1.9299, atol=1e-3)


def test_sums_of_squares_each_line_wins_its_own_criterion():
    st = m.summary_stats(X, Y)
    v_ols, p_ols = m.residual_sums(X, Y, st["ols_yx"])
    v_pc1, p_pc1 = m.residual_sums(X, Y, st["pc1"])
    assert np.isclose(v_ols, 5.1)
    assert v_ols < v_pc1 and p_pc1 < p_ols
    assert np.isclose(p_pc1, 4 * st["eigval"][1])         # (n - 1) * lambda_2


def test_zero_covariance_gives_axis_parallel_line():
    x = np.array([-1.0, 1.0, -1.0, 1.0])
    y = np.array([-2.0, -2.0, 2.0, 2.0])                  # s_xy = 0 exactly, s_yy > s_xx
    st = m.summary_stats(x, y)
    assert st["pc1"].is_vertical and np.isinf(st["pc1"].slope)


def test_isotropic_cloud_is_not_identified():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(2000, 2))
    assert m.summary_stats(z[:, 0], z[:, 1])["p_sphericity"] > 0.01


def test_deming_limits():
    st = m.summary_stats(X, Y)
    big = m.deming_line(st["S"], st["centroid"], 1e8).slope
    small = m.deming_line(st["S"], st["centroid"], 1e-8).slope
    assert np.isclose(big, st["ols_yx"].slope, rtol=1e-4)
    assert np.isclose(small, st["ols_xy"].slope, rtol=1e-4)
    assert np.isclose(m.deming_line(st["S"], st["centroid"], 1.0).slope, st["pc1"].slope)


def test_trajectories_cross_contours_at_right_angles():
    sigma = np.array([[1.0, 0.5], [0.5, 1.0]])
    fig, ax = plt.subplots()
    info = m.draw_trajectories(ax, np.zeros(2), sigma)
    plt.close(fig)
    assert np.isclose(info["exponent"], 3.0)               # (1 + rho) / (1 - rho)
    assert info["max_dev_from_90_deg"] < 0.5
    assert info["max_ode_vs_closed"] < 1e-6
