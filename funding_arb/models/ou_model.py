"""
Ornstein-Uhlenbeck (OU) model for funding rate mean reversion.

The OU process is the standard mathematical model for any quantity that:
  1. Wanders randomly (like a random walk)
  2. But is continuously pulled back toward a long-run average

Funding rates satisfy both conditions by design:
  1. They fluctuate with market sentiment (random component)
  2. The exchange mechanism pulls them back toward zero (mean reversion)

The continuous-time OU stochastic differential equation (SDE) is:
    dr(t) = θ(μ - r(t))dt + σ dW(t)

Where:
    r(t)  = funding rate at time t
    θ     = mean reversion speed (how strong the pull-back force is)
    μ     = long-run equilibrium (what the rate reverts toward)
    σ     = volatility (how noisily it wanders)
    dW(t) = Brownian motion increment (random noise)

In plain English:
    dr = θ(μ - r)dt  ← deterministic pull toward μ, proportional to how far away
       + σ dW        ← random noise added on top

We work in discrete time (one period = one 8-hour funding interval), where
the continuous SDE has an exact discrete solution:

    r(t+1) = a + b·r(t) + ε(t)

This is just an AR(1) regression (autoregressive model of order 1), which
we can fit with ordinary least squares (OLS). The mapping back to OU
parameters is:

    b = e^(-θ)          → θ = -log(b)
    a = μ(1-b)          → μ = a/(1-b)
    σ_ε = std(residuals)  [noise per period]

The key output for the signal layer is the z-score:

    z = (r_current - μ) / σ_eq

where σ_eq is the "equilibrium standard deviation" -- the standard
deviation of the funding rate under its own stationary distribution.

z = 2 means "the current rate is 2 standard deviations above its own
equilibrium" -- historically rare, likely to revert, good entry signal.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd


@dataclass
class OUParameters:
    """
    Fitted parameters of an Ornstein-Uhlenbeck process.

    All time units are in periods (one period = one 8-hour funding interval).
    """

    theta: float
    """
    Mean reversion speed (per period).
    Higher = faster snap-back to equilibrium.
    A theta of 0.1 means ~10% of any deviation is eliminated each period.
    """

    mu: float
    """
    Long-run equilibrium the rate reverts toward.
    For BTC/USDT perps this is typically close to, but not exactly, zero.
    """

    sigma: float
    """
    Per-period noise volatility (standard deviation of the AR(1) residuals).
    How wildly the rate wanders each 8-hour period.
    """

    sigma_eq: float
    """
    Equilibrium (stationary) standard deviation.
    This is the standard deviation of the funding rate's own long-run
    distribution -- what we divide by to compute the z-score.

    Derived from the AR(1) variance formula:
        sigma_eq = sigma / sqrt(1 - b^2)   where b = e^(-theta)
    """

    half_life: float
    """
    How many periods it takes for a deviation from mu to shrink by half.
    Computed as log(2) / theta.

    Example: half_life = 6 means a deviation of 0.01% above mu will
    shrink to 0.005% above mu after 6 funding periods (48 hours).
    """

    def __str__(self) -> str:
        return (
            f"OUParameters("
            f"θ={self.theta:.4f}, "
            f"μ={self.mu:.6f}, "
            f"σ={self.sigma:.6f}, "
            f"σ_eq={self.sigma_eq:.6f}, "
            f"half_life={self.half_life:.1f} periods)"
        )


class OUModel:
    """
    Fits an Ornstein-Uhlenbeck process to a time series via OLS and
    computes z-scores measuring how extreme the current rate is relative
    to its own stationary distribution.
    """

    # Need enough data for OLS to be statistically meaningful.
    # 90 periods = 30 days of 8-hourly data -- a sensible minimum.
    MIN_OBSERVATIONS = 30

    def fit(self, rates: np.ndarray) -> OUParameters:
        """
        Estimate OU parameters from a 1D array of funding rates via OLS.

        Method: regress r(t+1) on r(t) to recover the AR(1) coefficients,
        then algebraically invert to get theta, mu, sigma.

        Parameters
        ----------
        rates : array of funding rate values, ordered oldest → newest

        Returns
        -------
        OUParameters with fitted theta, mu, sigma, sigma_eq, half_life

        Raises
        ------
        ValueError if fewer than MIN_OBSERVATIONS data points are provided
        """
        rates = np.asarray(rates, dtype=float)

        if len(rates) < self.MIN_OBSERVATIONS:
            raise ValueError(
                f"OUModel.fit requires at least {self.MIN_OBSERVATIONS} observations, "
                f"got {len(rates)}. Increase the lookback window."
            )

        # --- OLS regression: r(t+1) = a + b*r(t) + eps ----------------------
        y = rates[1:]   # r(t+1): the "next" rate
        x = rates[:-1]  # r(t):   the "current" rate

        x_mean = x.mean()
        y_mean = y.mean()
        cov_xy = np.sum((x - x_mean) * (y - y_mean))
        var_x  = np.sum((x - x_mean) ** 2)

        b = cov_xy / var_x          # AR(1) coefficient (slope)
        a = y_mean - b * x_mean     # AR(1) intercept

        # --- Clamp b to (0, 1) -----------------------------------------------
        # b must be in (0, 1) for valid mean reversion.
        # b >= 1 would imply explosive (non-stationary) behaviour.
        # b <= 0 would imply oscillation, which funding rates don't exhibit.
        # In practice this rarely triggers; if it does, the window data is
        # pathological (e.g. all identical values).
        b = float(np.clip(b, 1e-6, 1.0 - 1e-6))

        # --- Recover OU parameters from AR(1) coefficients -------------------
        theta     = -np.log(b)         # mean reversion speed
        mu        = a / (1.0 - b)      # long-run equilibrium
        residuals = y - (a + b * x)    # OLS residuals
        sigma     = float(residuals.std(ddof=2))   # per-period noise vol

        # Stationary std via AR(1) variance formula: Var = sigma^2 / (1 - b^2)
        sigma_eq  = sigma / np.sqrt(1.0 - b ** 2)
        half_life = np.log(2.0) / theta

        return OUParameters(
            theta=float(theta),
            mu=float(mu),
            sigma=float(sigma),
            sigma_eq=float(sigma_eq),
            half_life=float(half_life),
        )

    def z_score(self, current_rate: float, params: OUParameters) -> float:
        """
        Compute the z-score of a single funding rate observation.

        z = (r - μ) / σ_eq

        Interpretation:
            z >  2  →  rate is unusually HIGH  → short perp / long spot
            z < -2  →  rate is unusually LOW   → long perp  / short spot
            |z| < 1 →  rate is near normal     → no trade

        Parameters
        ----------
        current_rate : the latest observed funding rate
        params       : OUParameters fitted on recent history

        Returns
        -------
        float z-score (dimensionless, in units of sigma_eq)
        """
        if params.sigma_eq == 0.0:
            return 0.0
        return (current_rate - params.mu) / params.sigma_eq

    def rolling_z_scores(
        self,
        rates: pd.Series,
        window: int = 90,
    ) -> pd.DataFrame:
        """
        Compute z-scores and OU parameters over a rolling window.

        For each time index t >= window:
          1. Fit OU on rates[t-window : t]  (the lookback window)
          2. Compute z-score for rates[t]   (the current observation)

        This is exactly how the signal layer will use this model in both
        the backtest and the live execution loop: we always fit on the
        past and score the present -- never peeking at future data.

        Parameters
        ----------
        rates  : pd.Series of funding rates, indexed by time, oldest first
        window : number of periods in the lookback window (default 90 = 30 days)

        Returns
        -------
        pd.DataFrame with columns [z_score, theta, mu, sigma, sigma_eq, half_life]
        First `window` rows are NaN (insufficient history to fit).
        """
        if window < self.MIN_OBSERVATIONS:
            raise ValueError(
                f"Window must be >= {self.MIN_OBSERVATIONS}, got {window}"
            )

        _COLS = ["z_score", "theta", "mu", "sigma", "sigma_eq", "half_life"]
        n = len(rates)
        rows = []

        for t in range(n):
            if t < window:
                # Not enough history yet -- emit NaN row
                rows.append({c: np.nan for c in _COLS})
                continue

            lookback = rates.iloc[t - window : t].values
            current  = float(rates.iloc[t])

            try:
                params = self.fit(lookback)
                z      = self.z_score(current, params)
                rows.append({
                    "z_score":   z,
                    "theta":     params.theta,
                    "mu":        params.mu,
                    "sigma":     params.sigma,
                    "sigma_eq":  params.sigma_eq,
                    "half_life": params.half_life,
                })
            except (ValueError, ZeroDivisionError, FloatingPointError):
                rows.append({c: np.nan for c in _COLS})

        return pd.DataFrame(rows, index=rates.index)


def simulate_ou(
    n: int,
    theta: float,
    mu: float,
    sigma: float,
    r0: Optional[float] = None,
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    Generate a synthetic OU time series with known parameters.

    Used by tests to verify that OUModel.fit() recovers the true parameters
    from data generated by the model itself.

    The discrete recursion (exact solution for Δt=1):
        b     = e^(-theta)
        a     = mu * (1 - b)
        eps   ~ N(0, sigma^2)
        r(t+1) = a + b*r(t) + eps(t)

    Parameters
    ----------
    n     : number of observations to generate
    theta : true mean reversion speed
    mu    : true long-run mean
    sigma : true per-period noise volatility
    r0    : starting value (defaults to mu if not provided)
    seed  : random seed for reproducibility
    """
    rng = np.random.default_rng(seed)
    b   = np.exp(-theta)
    a   = mu * (1.0 - b)
    r   = np.empty(n)
    r[0] = r0 if r0 is not None else mu

    for t in range(1, n):
        r[t] = a + b * r[t - 1] + rng.normal(0.0, sigma)

    return r
