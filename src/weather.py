"""
Shared helpers for the extreme-weather alert analysis.

Everything here is a small, direct implementation of a step that is used in
more than one notebook. The intention is to remove copy-paste between the
temperature and rainfall pipelines, not to build an abstraction layer:
each function does one thing and returns plain numpy arrays or pandas objects.

Pipeline the helpers support
----------------------------
1. Seasonal climatology
       fourier_design      -> design matrix of the truncated Fourier series
       fit_seasonal_mean   -> least squares fit of the seasonal mean
       fit_seasonal_quantile -> quantile regression fit of a seasonal quantile
       fit_wet_probability -> logistic GLM for the probability of a wet day
       seasonal_climatology / wet_day_climatology -> per-site tables

2. Extreme value analysis on the excesses above the seasonal threshold
       mean_residual_life  -> threshold-choice diagnostic
       fit_gpd             -> generalised Pareto fit of the excesses
       return_excess       -> excess corresponding to a target event rate

3. Declustering
       cluster_ids         -> run-length declustering of an exceedance flag
       cluster_maxima      -> one representative row per cluster
       cluster_summary     -> sensitivity of the clustering to the run length

Conventions
-----------
theta is the seasonal angle, theta = 2*pi*(doy - 1) / year_length, with
year_length equal to 366 in a leap year and 365 otherwise. This makes the
angle of a given calendar date essentially identical in leap and non-leap
years, which is why thresholds are always evaluated from theta rather than
looked up by day-of-year (see `threshold_table` for the operational export).
"""

import numpy as np
import pandas as pd

import statsmodels.api as sm
from statsmodels.regression.quantile_regression import QuantReg
from scipy.stats import genpareto


# ----------------------------------------------------------------------
# Project-wide constants
# ----------------------------------------------------------------------

# WMO climate normal period, used as the fixed reference climatology for
# every threshold in this report.
BASELINE_START = pd.Timestamp("1991-01-01")
BASELINE_END = pd.Timestamp("2020-12-31")
BASELINE_YEARS = 30

# Number of harmonics in the truncated Fourier series.
K_HARMONICS = 3

# A day counts as "wet" at or above this amount.
WET_DAY_MM = 1.0

# Seasonal quantile used as the extreme-value threshold.
THRESHOLD_QUANTILE = "q98"

# Run length (in days) used to decluster exceedances.
RUN_LENGTH = 3

# The four sites used as worked examples, chosen to span a useful range of
# New Zealand climates: a warm northern site, a dry eastern-plains site, a
# cool southern site, and a wetter western site.
EXAMPLE_SITES = [
    "Hamilton (Waikato)",
    "Christchurch (Canterbury)",
    "Gore (Southland)",
    "New Plymouth (Taranaki)",
]

MONTH_LABELS = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
]

# Day-of-year at the start of each month (non-leap year), for axis ticks.
MONTH_DOY = [1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335]


# ----------------------------------------------------------------------
# 1. Seasonal climatology
# ----------------------------------------------------------------------

def fourier_design(theta, n_harmonics=K_HARMONICS):
    """Design matrix [1, cos(k.theta), sin(k.theta) for k = 1..n_harmonics].

    theta is the seasonal angle in radians. The returned array has one row
    per observation and 1 + 2 * n_harmonics columns.
    """
    theta = np.asarray(theta, dtype=float)

    columns = [np.ones_like(theta)]

    for k in range(1, n_harmonics + 1):
        columns.append(np.cos(k * theta))
        columns.append(np.sin(k * theta))

    return np.column_stack(columns)


def fit_seasonal_mean(theta, y, n_harmonics=K_HARMONICS):
    """Least squares fit of the seasonal mean. Returns the coefficients."""
    X = fourier_design(theta, n_harmonics)

    beta, *_ = np.linalg.lstsq(X, y, rcond=None)

    return beta


def fit_seasonal_quantile(theta, y, tau, n_harmonics=K_HARMONICS,
                          max_iter=6000):
    """Quantile regression fit of the tau-quantile. Returns the coefficients.

    The seasonal quantile is what makes the definition of "rare" move with
    the calendar: the same value of tau corresponds to a different absolute
    temperature in January than in July.
    """
    X = fourier_design(theta, n_harmonics)

    result = QuantReg(y, X).fit(q=tau, max_iter=max_iter)

    return result.params


def fit_wet_probability(theta, is_wet, n_harmonics=K_HARMONICS):
    """Logistic GLM for the probability of a wet day. Returns coefficients.

    Rainfall needs two models because most days are dry: this one is the
    occurrence model, the intensity model is a quantile regression on the
    wet days only.
    """
    X = fourier_design(theta, n_harmonics)

    model = sm.GLM(is_wet, X, family=sm.families.Binomial())

    return model.fit().params


def evaluate(beta, theta, n_harmonics=K_HARMONICS):
    """Evaluate a fitted Fourier model at the given seasonal angles."""
    return fourier_design(theta, n_harmonics) @ beta


def evaluate_logistic(beta, theta, n_harmonics=K_HARMONICS):
    """Evaluate a fitted logistic Fourier model, returning a probability."""
    eta = evaluate(beta, theta, n_harmonics)

    return 1.0 / (1.0 + np.exp(-eta))


# The canonical day-of-year grid used to export a climatology curve.
# It is built on a leap-year calendar so that 29 February has its own row.
def calendar_grid():
    """A 366-row table of (doy, month, day, theta) on a leap-year calendar."""
    dates = pd.date_range("2020-01-01", "2020-12-31", freq="D")

    return pd.DataFrame({
        "doy": np.arange(1, 367),
        "month": dates.month,
        "day": dates.day,
        "theta": 2.0 * np.pi * (np.arange(1, 367) - 1.0) / 366.0,
    })


CALENDAR = calendar_grid()


def seasonal_climatology(base, value_col, taus, n_harmonics=K_HARMONICS,
                         min_obs=3000):
    """Per-site seasonal mean and quantile curves for a continuous variable.

    `base` is the baseline-period daily data with columns site, theta and
    `value_col`. Returns one row per site and day of the calendar grid, with
    a `mean` column and one column per quantile (q50, q95, ...), plus the
    fitted coefficients so that thresholds can be evaluated at any theta.
    """
    rows = []
    coefficients = {}

    for site, g in base.groupby("site"):

        y = g[value_col].to_numpy(dtype=float)
        theta = g["theta"].to_numpy(dtype=float)

        ok = np.isfinite(y)

        # Skip sites without enough data to fit 7 coefficients sensibly.
        if ok.sum() < min_obs:
            continue

        beta_mean = fit_seasonal_mean(theta[ok], y[ok], n_harmonics)

        out = pd.DataFrame({
            "site": site,
            "doy": CALENDAR["doy"],
            "month": CALENDAR["month"],
            "day": CALENDAR["day"],
            "theta": CALENDAR["theta"],
            "mean": evaluate(beta_mean, CALENDAR["theta"], n_harmonics),
        })

        site_coefficients = {"mean": beta_mean}

        for tau in taus:
            beta_tau = fit_seasonal_quantile(
                theta[ok], y[ok], tau, n_harmonics
            )

            name = f"q{int(round(tau * 100)):02d}"

            out[name] = evaluate(beta_tau, CALENDAR["theta"], n_harmonics)

            site_coefficients[name] = beta_tau

        rows.append(out)
        coefficients[site] = site_coefficients

    return pd.concat(rows, ignore_index=True), coefficients


def wet_day_climatology(base, taus, wet_day_mm=WET_DAY_MM,
                        n_harmonics=K_HARMONICS, min_obs=3000):
    """Per-site rainfall climatology: wet-day probability and wet-day quantiles.

    Model 1 (occurrence) is fitted on every day, model 2 (intensity) on the
    wet days only. Returns the same shape of table as `seasonal_climatology`,
    with a `p_wet` column and `wet_q*` columns.
    """
    rows = []
    coefficients = {}

    for site, g in base.groupby("site"):

        r = g["rain_mm"].to_numpy(dtype=float)
        theta = g["theta"].to_numpy(dtype=float)

        ok = np.isfinite(r)

        if ok.sum() < min_obs:
            continue

        # ---- Model 1: does it rain at all?
        is_wet = (r[ok] >= wet_day_mm).astype(float)

        beta_wet = fit_wet_probability(theta[ok], is_wet, n_harmonics)

        out = pd.DataFrame({
            "site": site,
            "doy": CALENDAR["doy"],
            "month": CALENDAR["month"],
            "day": CALENDAR["day"],
            "theta": CALENDAR["theta"],
            "p_wet": evaluate_logistic(
                beta_wet, CALENDAR["theta"], n_harmonics
            ),
        })

        site_coefficients = {"p_wet": beta_wet}

        # ---- Model 2: given that it rains, how much?
        wet_mask = ok & (r >= wet_day_mm)

        for tau in taus:
            beta_tau = fit_seasonal_quantile(
                theta[wet_mask], r[wet_mask], tau, n_harmonics
            )

            name = f"wet_q{int(round(tau * 100)):02d}"

            out[name] = evaluate(beta_tau, CALENDAR["theta"], n_harmonics)

            site_coefficients[name] = beta_tau

        rows.append(out)
        coefficients[site] = site_coefficients

    return pd.concat(rows, ignore_index=True), coefficients


def save_coefficients(coefficients, path):
    """Write the fitted Fourier coefficients to a tidy CSV.

    One row per site and model, one column per coefficient. Keeping these
    is what allows a threshold to be recomputed exactly, at any date, without
    refitting - which is the property that makes the alert reproducible.
    """
    rows = []

    for site, models in coefficients.items():
        for name, beta in models.items():
            row = {"site": site, "model": name}
            row.update({f"b{i}": v for i, v in enumerate(np.asarray(beta))})
            rows.append(row)

    frame = pd.DataFrame(rows)
    frame.to_csv(path, index=False)

    return frame


def load_coefficients(path):
    """Read back a coefficient table written by `save_coefficients`."""
    frame = pd.read_csv(path)

    beta_cols = [c for c in frame.columns if c.startswith("b")]

    coefficients = {}

    for (site, name), g in frame.groupby(["site", "model"]):
        coefficients.setdefault(site, {})[name] = (
            g[beta_cols].to_numpy(dtype=float)[0]
        )

    return coefficients


def seasonal_threshold(coefficients, site, name, theta,
                       n_harmonics=K_HARMONICS):
    """Threshold for each observation, evaluated at that day's own theta.

    Using theta directly instead of merging a 366-row table on day-of-year
    avoids a one-day misalignment in leap years (after 29 February the
    day-of-year of a calendar date shifts by one).
    """
    return evaluate(coefficients[site][name], theta, n_harmonics)


# ----------------------------------------------------------------------
# 2. Extreme value analysis
# ----------------------------------------------------------------------

def mean_residual_life(excess, n_points=30, max_percentile=90):
    """Mean residual life diagnostic for a set of positive excesses.

    Under a generalised Pareto model the mean excess above u is linear in u,
    so the plot is used to pick the lowest threshold above which the curve
    looks straight. Returns (u values, mean excess, number of exceedances).
    """
    excess = np.asarray(excess, dtype=float)
    excess = excess[np.isfinite(excess) & (excess > 0)]

    u_values = np.percentile(
        excess, np.linspace(0, max_percentile, n_points)
    )

    mrl = []
    counts = []

    for u in u_values:
        tail = excess[excess > u] - u

        mrl.append(tail.mean() if len(tail) else np.nan)
        counts.append(len(tail))

    return u_values, np.asarray(mrl), np.asarray(counts)


def fit_gpd(excess):
    """Fit a generalised Pareto distribution to positive excesses.

    The location is fixed at zero because the excesses are already measured
    relative to the threshold. Returns (xi, sigma, n).

    xi is the shape parameter: xi > 0 is a heavy tail, xi = 0 an exponential
    tail, xi < 0 a tail with a finite upper end point.
    sigma is the scale parameter, in the units of the variable.
    """
    excess = np.asarray(excess, dtype=float)
    excess = excess[np.isfinite(excess) & (excess > 0)]

    xi, _, sigma = genpareto.fit(excess, floc=0)

    return xi, sigma, len(excess)


def return_excess(xi, sigma, rate_per_year, events_per_year=1.0):
    """Excess whose expected frequency is `events_per_year` per year.

    `rate_per_year` is the rate at which the threshold itself is exceeded.
    Among those exceedances we want the level that is beaten, on average,
    `events_per_year` times a year, so the target exceedance probability is
    events_per_year / rate_per_year.
    """
    target_probability = events_per_year / rate_per_year

    # The threshold itself already fires at `rate_per_year`. If the caller
    # asks for a rate at least that high, no positive excess can deliver it,
    # so the answer is the threshold itself. This is a real constraint, not
    # an edge case: at a dry site the wet-day q98 may be crossed fewer than
    # twice a year, which caps how frequent the mildest alert tier can be.
    if target_probability >= 1.0:
        return 0.0

    return genpareto.ppf(
        1.0 - target_probability, c=xi, loc=0, scale=sigma
    )


def gpd_exceedance_probability(excess, xi, sigma, rate_per_year):
    """Expected number of events per year above threshold + `excess`."""
    survival = genpareto.sf(excess, c=xi, loc=0, scale=sigma)

    return rate_per_year * survival


# ----------------------------------------------------------------------
# 3. Declustering
# ----------------------------------------------------------------------

def cluster_ids(exceed, run=RUN_LENGTH):
    """Label runs of exceedances that are separated by fewer than `run` days.

    `exceed` is a boolean array ordered by date, with one entry per calendar
    day (dry or non-exceeding days included, so the gaps are real gaps).
    Returns an array the same length as `exceed`, holding the cluster number
    on exceedance days and NaN elsewhere.

    A new cluster starts when at least `run` non-exceeding days have passed
    since the previous exceedance.
    """
    exceed = np.asarray(exceed, dtype=bool)

    ids = np.full(len(exceed), np.nan)

    current = -1
    gap = run  # so that the first exceedance always opens a cluster

    for i, is_exceed in enumerate(exceed):

        if is_exceed:
            if gap >= run:
                current += 1

            ids[i] = current
            gap = 0

        else:
            gap += 1

    return ids


def cluster_maxima(df, value_col="excess", cluster_col="cluster"):
    """Keep one row per cluster: the day with the largest excess.

    Taking the maximum is the conservative choice for a safety alert, and it
    keeps the threshold and the observation on the same row, so the excess of
    the representative day is the excess actually observed on that day.
    """
    keep = df.groupby(cluster_col)[value_col].idxmax()

    return df.loc[keep].sort_values("date").reset_index(drop=True)


def cluster_summary(exceed, run_lengths, years=BASELINE_YEARS):
    """Sensitivity of the declustering to the run length.

    Returns a table with, for each run length, the number of clusters, the
    mean cluster size, the extremal index estimate (clusters / exceedances)
    and the implied number of independent events per year.
    """
    exceed = np.asarray(exceed, dtype=bool)

    n_exceed = int(exceed.sum())

    rows = []

    for run in run_lengths:
        ids = cluster_ids(exceed, run)

        n_clusters = int(np.nanmax(ids)) + 1 if n_exceed else 0

        rows.append({
            "run": run,
            "n_exceed": n_exceed,
            "n_clusters": n_clusters,
            "mean_cluster_size": n_exceed / n_clusters,
            "extremal_index": n_clusters / n_exceed,
            "events_per_year": n_clusters / years,
        })

    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# 4. Operational export
# ----------------------------------------------------------------------

def threshold_table(coefficients, site, quantile_name, excess,
                    n_harmonics=K_HARMONICS):
    """The 366-row lookup table that an alerting service would ship.

    One row per calendar date (including 29 February), holding the seasonal
    quantile and the alert threshold. A day is labelled extreme purely by
    comparing the observation against the row for its calendar date, so the
    label is reproducible without refitting anything.
    """
    q = seasonal_threshold(
        coefficients, site, quantile_name, CALENDAR["theta"], n_harmonics
    )

    return pd.DataFrame({
        "site": site,
        "month": CALENDAR["month"],
        "day": CALENDAR["day"],
        "doy": CALENDAR["doy"],
        quantile_name: q,
        "alert_threshold": q + excess,
    })


# ----------------------------------------------------------------------
# 5. Trend extension (Section 6)
# ----------------------------------------------------------------------

def trend_design(theta, t_years, n_harmonics=K_HARMONICS):
    """Fourier design matrix with one extra column for a linear time trend.

    The extended model is
        y(theta, t) = seasonal(theta) + mu * t
    where t is measured in years from the centre of the record, so that mu
    is a warming (or wetting) rate in units per year and the seasonal part
    keeps its usual interpretation.
    """
    X = fourier_design(theta, n_harmonics)

    return np.column_stack([X, np.asarray(t_years, dtype=float)])


def fit_trend(theta, t_years, y, tau=None, n_harmonics=K_HARMONICS,
              max_iter=6000):
    """Fit the seasonal-plus-trend model. Returns (coefficients, mu).

    With tau=None the fit is a least squares fit of the mean; with tau set
    it is a quantile regression, which is what matters for a threshold that
    lives in the upper tail.
    """
    X = trend_design(theta, t_years, n_harmonics)

    if tau is None:
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    else:
        beta = QuantReg(y, X).fit(q=tau, max_iter=max_iter).params

    return beta, beta[-1]
