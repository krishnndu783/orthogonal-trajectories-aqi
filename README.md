# Correlation geometry on air-quality data

![tests](https://github.com/<your-username>/correlation-geometry-aqi/actions/workflows/tests.yml/badge.svg)

A Python study of how four things fit together on one scatter plot of two measured variables:

1. the correlation coefficient,
2. the regression lines (OLS of y on x, OLS of x on y, and orthogonal regression, which is the first principal axis),
3. the density ellipses of a bivariate normal distribution,
4. the curves that cross every ellipse at a right angle (orthogonal trajectories), derived from an ODE and solved both in closed form and numerically.

The same code is run on simulated data, on PM2.5 against PM10 for Kolkata (CPCB monitors, via the Kaggle data set "Air Quality Data in India"), and on CO against a low-cost sensor from the UCI Air Quality data set.

<p align="center">
  <img src="results/figures/trajectories_grid.png" width="95%" alt="Density ellipses and orthogonal trajectories for five correlations">
</p>

## What is in the repository

| Part | What it does |
| --- | --- |
| Simulation | Draws bivariate normal samples for rho = -0.9, -0.5, 0, 0.5, 0.9 (n = 500, sigma = (1, 2), seed 2026) and checks every estimate against its known value. |
| Lines | OLS both ways, orthogonal regression (total least squares), and Deming regression for an assumed error-variance ratio. Each line is stored as a point and a direction vector, so vertical lines and zero covariance cause no failures. |
| Contours | Density ellipses at the 50, 90 and 99% levels, from the fitted mean and covariance. |
| Trajectories | The ODE for the orthogonal trajectories, its closed-form solution, a numerical solution, and a check that the paths meet the ellipses at 90 degrees. |
| Diagnostics | Observed coverage of the ellipses, Mahalanobis QQ plot, Mardia skewness and kurtosis tests, OLS residual checks, residual autocorrelation. |
| Stability | Month-by-month r, OLS slope and PC1 angle with moving-block bootstrap intervals, plus a per-station table. |

## Results on the Kolkata data

Source: Kaggle "Air Quality Data in India (2015 to 2020)", `station_day.csv` joined with `stations.csv`. In this data set West Bengal means Kolkata only: 7 WBPCB stations, 10 April 2018 to 1 July 2020, 3,021 daily records with both PM2.5 and PM10.

| | Raw units (ug/m3) | Log scale |
| --- | --- | --- |
| Correlation r | 0.950 | 0.954 |
| OLS slope, PM2.5 on PM10 | 0.549 | 1.034 |
| Orthogonal (PC1) slope | 0.564 | 1.087 |
| PC1 angle | 29.4 deg (SE 0.15) | 47.4 deg (SE 0.16) |
| Vertical sum of squares, OLS / orthogonal | 807,391 / 812,311 | 226.7 / 232.9 |
| Perpendicular sum of squares, OLS / orthogonal | 620,208 / 616,523 | 109.6 / 106.7 |
| Deming slope range over the error-variance ratio | 0.550 to 0.609 (0.564 at equal errors) | 1.035 to 1.134 (1.087 at equal errors) |

Each line is best on the distance it minimises. The gap is small because r is high: about 0.6% on the raw scale and 2.6% on the log scale.

<p align="center">
  <img src="results/figures/wb_log.png" width="48%" alt="Log-scale fit with ellipses and lines">
  <img src="results/figures/wb_trajectories_log.png" width="48%" alt="Orthogonal trajectories on the log scale">
</p>

Findings from the checks:

- The log scale is much closer to bivariate normal than the raw scale. The 50% ellipse holds 55.6% of the log-scale points and 78.5% of the raw points. Mardia's tests still reject normality on both scales, with p below 0.001.
- Residuals are strongly autocorrelated (lag-1 autocorrelation 0.75 raw, 0.67 log; Durbin-Watson 0.50 and 0.66), so intervals that assume independent rows are too narrow. The records are also stacked across seven stations.
- By month of the year (all years pooled), r is lowest in April (0.74) and May (0.78), and the PC1 angle drops to 20.6 and 17.5 degrees against 29.4 for the full sample. The bands in those months are wide. April and May 2020 are in the data; the effect of the lockdown was not tested.
- By station, r runs from 0.92 to 0.98 and the PC1 angle from 25.8 to 32.0 degrees.

<p align="center">
  <img src="results/figures/wb_time_sensitivity.png" width="55%" alt="Stability of r, slope and PC1 angle by month of the year">
</p>

## Results on the UCI CO data

Hourly CO(GT) against the PT08.S1(CO) sensor, 7,344 complete pairs out of 9,357. These numbers come from running `src/correlation_geometry_project.py`.

| | Value |
| --- | --- |
| r | 0.879 |
| Standardised: OLS slope / orthogonal slope | 0.879 / 1.000 (45 degrees by construction) |
| Vertical sum of squares, OLS / orthogonal | 1,665.8 / 1,772.8 |
| Perpendicular sum of squares, OLS / orthogonal | 939.4 / 886.4 |
| Raw-unit slope range under Deming regression | 0.00578 to 0.00747 mg/m3 per sensor unit |
| Share of points inside the 50% ellipse | 59.0% |

On raw units the sensor variance is about 23,000 times the CO variance, so the orthogonal line is the OLS line there, and perpendicular distances mean little because the axes have different units. That is why the geometry on this data set is read on z-scores.

## Method notes

For centred data and a unit direction $v$, the sum of squared perpendicular distances is

$$\sum_i d_i^2 = (n-1)\,\bigl(\operatorname{tr} S - v^\top S v\bigr),$$

which is smallest when $v$ is the leading eigenvector of the sample covariance matrix $S$. So orthogonal regression and the first principal axis are the same line. The code builds it once and checks the equality numerically.

For $Z \sim N(\mu, \Sigma)$ the contours are $q(z) = (z-\mu)^\top \Sigma^{-1} (z-\mu) = k$ with $k = -2\ln(1-p)$ for the $p$ ellipse. Curves crossing them at right angles solve $dz/dt = -\Sigma^{-1}(z-\mu)$. In principal-axis coordinates $u = V^\top (z-\mu)$ this gives

$$|u_2| = C\,|u_1|^{\lambda_1/\lambda_2},$$

so every trajectory ends at $\mu$, tangent to the first principal axis. With unit variances the exponent is $(1+|\rho|)/(1-|\rho|)$.

Deming regression with a known ratio $\delta = \mathrm{Var}(\text{error in } y)/\mathrm{Var}(\text{error in } x)$ gives

$$\hat\beta_1 = \frac{(s_{yy}-\delta s_{xx}) + \sqrt{(s_{yy}-\delta s_{xx})^2 + 4\delta s_{xy}^2}}{2 s_{xy}}.$$

The full derivations, with a five-point example worked by hand, are in `docs/explanation_from_scratch.docx`.

## Limits to keep in mind

- PM2.5 is part of PM10, so the two are physically linked. They are not two noisy readings of one hidden quantity, and the errors-in-variables reading of orthogonal regression is weak for this pair.
- The slope under orthogonal or Deming regression depends on an error-variance ratio that the data cannot supply. The sensitivity plot shows how much.
- The normal model is a rough fit even on the log scale. Standard errors that assume independent rows are too small because the series are autocorrelated.
- Kolkata is the only West Bengal city in this Kaggle data set.
- The standard error of the principal-axis angle, the Mauchly sphericity approximation and the Mardia null distributions are standard results used without proof here.

## Quick start

```bash
git clone https://github.com/<your-username>/correlation-geometry-aqi.git
cd correlation-geometry-aqi
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/wb_aqi_geometry_project.py            # simulation + Kolkata PM2.5 vs PM10
python src/correlation_geometry_project.py       # simulation + UCI CO vs sensor (downloads the data)
```

Figures are written to `./figures` and tables to `./tables`. The saved outputs from my runs are in `results/`, and the full console output of the Kolkata run is in `results/console_output.txt`.

To use the full Kaggle files, put `station_day.csv` and `stations.csv` in `data/` (see `data/README.md`). To use another state or pair of pollutants, change `STATE_NAME`, `X_NAME` and `Y_NAME` at the top of `src/wb_aqi_geometry_project.py`. If the column detection picks the wrong column, set `COLS` there.

Run the tests with:

```bash
pip install -r requirements-dev.txt
pytest
```

The tests check the formulas against the five-point example, the identity between orthogonal regression and PC1, the limits of Deming regression, the zero-covariance case, and the right-angle property of the trajectories.

## Layout

```
src/        correlation_geometry_project.py, wb_aqi_geometry_project.py
data/       West Bengal subset of the Kaggle data, and notes on the other data sets
results/    figures, tables and console output from my runs
docs/       slides (UCI version) and two Word explanations
tests/      pytest checks
```

## Data credits

- Kaggle, "Air Quality Data in India (2015 to 2020)", Rohan Rao, compiled from the Central Pollution Control Board (CPCB), Government of India.
- UCI Machine Learning Repository, "Air Quality" data set.

## Licence

Code: MIT, see `LICENSE`. The data keep the terms of their original sources.

Author: Krishnendu.
