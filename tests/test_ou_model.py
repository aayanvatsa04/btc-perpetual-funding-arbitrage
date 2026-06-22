"""
Tests for the OUModel parameter estimation and z-score logic.

Strategy: generate synthetic OU data with *known* true parameters using
simulate_ou(), then verify OUModel.fit() recovers those parameters within
a reasonable tolerance. This is the standard way to test statistical
estimators -- you can only check correctness when you know the ground truth.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from funding_arb.models.ou_model import OUModel, OUParameters, simulate_ou


# True parameters used across tests. Chosen to be realistic for
# BTC/USDT funding rates (rates typically in range [-0.001, 0.001]).
TRUE_THETA    = 0.15    # moderate mean reversion speed
TRUE_MU       = 0.0001  # small positive equilibrium (typical for BTC)
TRUE_SIGMA    = 0.0003  # per-period noise vol
N_LARGE       = 2000    # enough data for tight parameter recovery
N_SMALL       = 50      # just above MIN_OBSERVATIONS


class TestSimulateOU:
    def test_output_shape(self):
        r = simulate_ou(100, theta=0.1, mu=0.0, sigma=0.001, seed=0)
        assert r.shape == (100,)

    def test_reproducible_with_seed(self):
        r1 = simulate_ou(100, theta=0.1, mu=0.0, sigma=0.001, seed=42)
        r2 = simulate_ou(100, theta=0.1, mu=0.0, sigma=0.001, seed=42)
        np.testing.assert_array_equal(r1, r2)

    def test_starts_at_r0(self):
        r = simulate_ou(10, theta=0.1, mu=0.0, sigma=0.001, r0=0.005, seed=0)
        assert r[0] == pytest.approx(0.005)

    def test_long_run_mean_near_mu(self):
        # With enough data, the sample mean of an OU series should be
        # close to its true mu.
        r = simulate_ou(5000, theta=0.2, mu=0.0002, sigma=0.0003, seed=1)
        assert np.mean(r) == pytest.approx(0.0002, abs=0.0001)


class TestOUModelFit:
    def test_recovers_theta_approximately(self):
        r = simulate_ou(N_LARGE, TRUE_THETA, TRUE_MU, TRUE_SIGMA, seed=0)
        params = OUModel().fit(r)
        # Large sample: expect within 20% of true value
        assert params.theta == pytest.approx(TRUE_THETA, rel=0.20)

    def test_recovers_mu_approximately(self):
        r = simulate_ou(N_LARGE, TRUE_THETA, TRUE_MU, TRUE_SIGMA, seed=0)
        params = OUModel().fit(r)
        # mu is a small number; use absolute tolerance
        assert params.mu == pytest.approx(TRUE_MU, abs=0.0001)

    def test_recovers_sigma_approximately(self):
        r = simulate_ou(N_LARGE, TRUE_THETA, TRUE_MU, TRUE_SIGMA, seed=0)
        params = OUModel().fit(r)
        assert params.sigma == pytest.approx(TRUE_SIGMA, rel=0.10)

    def test_half_life_positive(self):
        r = simulate_ou(N_LARGE, TRUE_THETA, TRUE_MU, TRUE_SIGMA, seed=0)
        params = OUModel().fit(r)
        assert params.half_life > 0

    def test_half_life_formula(self):
        # half_life = log(2) / theta, verify the relationship holds
        r = simulate_ou(N_LARGE, TRUE_THETA, TRUE_MU, TRUE_SIGMA, seed=0)
        params = OUModel().fit(r)
        expected_hl = np.log(2) / params.theta
        assert params.half_life == pytest.approx(expected_hl, rel=1e-6)

    def test_sigma_eq_exceeds_sigma(self):
        # sigma_eq = sigma / sqrt(1 - b^2) > sigma since sqrt(1-b^2) < 1
        r = simulate_ou(N_LARGE, TRUE_THETA, TRUE_MU, TRUE_SIGMA, seed=0)
        params = OUModel().fit(r)
        assert params.sigma_eq > params.sigma

    def test_raises_on_too_few_observations(self):
        r = simulate_ou(10, TRUE_THETA, TRUE_MU, TRUE_SIGMA, seed=0)
        with pytest.raises(ValueError, match="at least"):
            OUModel().fit(r)

    def test_fits_on_minimum_observations(self):
        r = simulate_ou(OUModel.MIN_OBSERVATIONS, TRUE_THETA, TRUE_MU, TRUE_SIGMA, seed=0)
        params = OUModel().fit(r)
        # Just check it doesn't raise and returns finite values
        assert np.isfinite(params.theta)
        assert np.isfinite(params.mu)
        assert np.isfinite(params.sigma)

    def test_theta_positive_for_mean_reverting_series(self):
        r = simulate_ou(N_LARGE, TRUE_THETA, TRUE_MU, TRUE_SIGMA, seed=0)
        params = OUModel().fit(r)
        assert params.theta > 0

    def test_returns_ou_parameters_instance(self):
        r = simulate_ou(N_LARGE, TRUE_THETA, TRUE_MU, TRUE_SIGMA, seed=0)
        params = OUModel().fit(r)
        assert isinstance(params, OUParameters)


class TestOUModelZScore:
    def test_z_score_zero_at_equilibrium(self):
        params = OUParameters(
            theta=0.1, mu=0.0001, sigma=0.0003, sigma_eq=0.0005, half_life=6.0
        )
        z = OUModel().z_score(0.0001, params)
        assert z == pytest.approx(0.0)

    def test_z_score_positive_above_mu(self):
        params = OUParameters(
            theta=0.1, mu=0.0001, sigma=0.0003, sigma_eq=0.0005, half_life=6.0
        )
        z = OUModel().z_score(0.0011, params)   # 0.001 above mu
        assert z > 0

    def test_z_score_negative_below_mu(self):
        params = OUParameters(
            theta=0.1, mu=0.0001, sigma=0.0003, sigma_eq=0.0005, half_life=6.0
        )
        z = OUModel().z_score(-0.0009, params)  # 0.001 below mu
        assert z < 0

    def test_z_score_magnitude(self):
        params = OUParameters(
            theta=0.1, mu=0.0, sigma=0.0003, sigma_eq=0.001, half_life=6.0
        )
        z = OUModel().z_score(0.002, params)   # 2 sigma_eq above mu
        assert z == pytest.approx(2.0)

    def test_z_score_zero_sigma_eq_returns_zero(self):
        params = OUParameters(
            theta=0.1, mu=0.0, sigma=0.0, sigma_eq=0.0, half_life=6.0
        )
        z = OUModel().z_score(0.001, params)
        assert z == 0.0


class TestOUModelRollingZScores:
    def _make_series(self, n: int, seed: int = 0) -> pd.Series:
        r = simulate_ou(n, TRUE_THETA, TRUE_MU, TRUE_SIGMA, seed=seed)
        idx = pd.date_range("2025-01-01", periods=n, freq="8h", tz="UTC")
        return pd.Series(r, index=idx, name="funding_rate")

    def test_output_has_same_length_as_input(self):
        s = self._make_series(200)
        result = OUModel().rolling_z_scores(s, window=90)
        assert len(result) == len(s)

    def test_first_window_rows_are_nan(self):
        window = 90
        s = self._make_series(200)
        result = OUModel().rolling_z_scores(s, window=window)
        assert result.iloc[:window]["z_score"].isna().all()

    def test_rows_after_window_are_not_nan(self):
        window = 90
        s = self._make_series(200)
        result = OUModel().rolling_z_scores(s, window=window)
        assert result.iloc[window:]["z_score"].notna().all()

    def test_output_columns(self):
        s = self._make_series(200)
        result = OUModel().rolling_z_scores(s, window=90)
        expected_cols = {"z_score", "theta", "mu", "sigma", "sigma_eq", "half_life"}
        assert set(result.columns) == expected_cols

    def test_index_matches_input(self):
        s = self._make_series(200)
        result = OUModel().rolling_z_scores(s, window=90)
        pd.testing.assert_index_equal(result.index, s.index)

    def test_raises_if_window_below_min(self):
        s = self._make_series(200)
        with pytest.raises(ValueError):
            OUModel().rolling_z_scores(s, window=10)

    def test_z_scores_are_reasonable_magnitude(self):
        # For a well-behaved OU series, z-scores should mostly stay
        # within [-4, 4] -- extreme values beyond this are rare.
        s = self._make_series(500)
        result = OUModel().rolling_z_scores(s, window=90)
        valid = result["z_score"].dropna()
        assert (valid.abs() < 5).all(), "Unexpected extreme z-scores -- check model"

    def test_half_life_all_positive(self):
        s = self._make_series(200)
        result = OUModel().rolling_z_scores(s, window=90)
        valid = result["half_life"].dropna()
        assert (valid > 0).all()
