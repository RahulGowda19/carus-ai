"""
Statistical forecasting: ARIMA price paths + GARCH volatility envelopes.

Replaces the old recursive CNN re-feed approach with statistically grounded
forecasts.  ARIMA generates a price path in one shot (no compounding error),
GARCH gives per-step conditional volatility (no hard-coded scaling).

Operates on **log-returns** so the series is stationary for both models.
Caches fitted models — refits only every REFIT_BARS bars or on demand.

Falls back to simple historical-mean / historical-vol if fitting fails.
"""

import logging
import time
from typing import Optional

import numpy as np

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

REFIT_BARS     = 100   # refit ARIMA/GARCH after this many new bars
MIN_OBS        = 120   # minimum observations needed to fit
MAX_P, MAX_Q   = 5, 5  # auto_arima search bounds
GARCH_P        = 1
GARCH_Q        = 1
CONFIDENCE     = 0.05  # 95% confidence interval


class StatForecaster:
    """
    Orchestrates ARIMA + GARCH fitting and forecasting.

    Usage
    -----
    >>> sf = StatForecaster()
    >>> sf.fit(close_prices)           # numpy array of close prices
    >>> prices, ci_lo, ci_hi = sf.forecast_prices(steps=10)
    >>> vols = sf.forecast_volatility(steps=10)
    """

    def __init__(self):
        self._arima_model = None
        self._garch_result = None
        self._arima_order: tuple = (2, 1, 2)  # default fallback
        self._last_fit_bar: int = 0
        self._bar_count: int = 0
        self._last_price: float = 0.0
        self._log_returns: Optional[np.ndarray] = None
        self._hist_vol: float = 0.005  # fallback historical vol
        self._hist_mean_ret: float = 0.0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self, close_prices: np.ndarray, force: bool = False):
        """
        Fit ARIMA and GARCH on the close price series.

        Parameters
        ----------
        close_prices : 1-D array of close prices (oldest → newest)
        force        : if True, refit even if the cache is still fresh
        """
        n = len(close_prices)
        self._last_price = float(close_prices[-1])
        self._bar_count = n

        # Compute log-returns
        valid = close_prices[close_prices > 0]
        if len(valid) < MIN_OBS:
            log.warning("StatForecaster: only %d prices, need %d — using fallback",
                        len(valid), MIN_OBS)
            self._log_returns = None
            return

        log_ret = np.diff(np.log(valid))
        # Remove any NaN / inf
        log_ret = log_ret[np.isfinite(log_ret)]
        if len(log_ret) < MIN_OBS - 1:
            log.warning("StatForecaster: insufficient finite log-returns")
            self._log_returns = None
            return

        self._log_returns = log_ret
        self._hist_mean_ret = float(np.mean(log_ret))
        self._hist_vol = float(np.std(log_ret))
        if self._hist_vol == 0:
            self._hist_vol = 0.005

        # Check if refit is needed
        bars_since_fit = n - self._last_fit_bar
        if not force and bars_since_fit < REFIT_BARS and self._arima_model is not None:
            return

        self._fit_arima(log_ret)
        self._fit_garch(log_ret)
        self._last_fit_bar = n

    def forecast_prices(self, steps: int = 10):
        """
        Forecast future price levels.

        Returns
        -------
        (prices, ci_lower, ci_upper) : each a 1-D array of length `steps`
        """
        if self._arima_model is not None:
            return self._arima_forecast(steps)
        else:
            return self._fallback_price_forecast(steps)

    def forecast_volatility(self, steps: int = 10) -> np.ndarray:
        """
        Forecast per-step volatility (as fraction of price).

        Returns
        -------
        1-D array of length `steps` — each entry is the expected
        standard deviation of return for that bar.
        """
        if self._garch_result is not None:
            return self._garch_forecast(steps)
        else:
            return self._fallback_vol_forecast(steps)

    @property
    def arima_order(self) -> tuple:
        return self._arima_order

    @property
    def last_price(self) -> float:
        return self._last_price

    @property
    def is_fitted(self) -> bool:
        return self._arima_model is not None or self._garch_result is not None

    def status_dict(self) -> dict:
        """Summary dict for display / API."""
        return {
            "arima_order": list(self._arima_order),
            "garch_order": [GARCH_P, GARCH_Q],
            "is_fitted": self.is_fitted,
            "bars_since_fit": self._bar_count - self._last_fit_bar,
            "hist_vol_pct": round(self._hist_vol * 100, 4),
        }

    # ------------------------------------------------------------------
    # ARIMA internals
    # ------------------------------------------------------------------

    def _fit_arima(self, log_ret: np.ndarray):
        """Fit auto-ARIMA on log-returns."""
        try:
            import pmdarima as pm

            t0 = time.time()
            model = pm.auto_arima(
                log_ret,
                start_p=1, start_q=1,
                max_p=MAX_P, max_q=MAX_Q,
                d=0,          # log-returns are already ~stationary
                seasonal=False,
                stepwise=True,
                suppress_warnings=True,
                error_action="ignore",
                trace=False,
            )
            elapsed = time.time() - t0
            self._arima_model = model
            self._arima_order = model.order
            log.info("ARIMA fit: order=%s  AIC=%.1f  (%.1fs)",
                     model.order, model.aic(), elapsed)
        except Exception as e:
            log.warning("ARIMA fit failed: %s — using fallback", e)
            self._arima_model = None

    def _arima_forecast(self, steps: int):
        """Generate price forecast from fitted ARIMA model."""
        try:
            fc, conf_int = self._arima_model.predict(
                n_periods=steps, return_conf_int=True, alpha=CONFIDENCE
            )
            # fc = predicted log-returns for each step
            # Convert cumulative log-returns → price levels
            cum_ret = np.cumsum(fc)
            prices = self._last_price * np.exp(cum_ret)

            # Confidence interval bounds
            cum_lo = np.cumsum(conf_int[:, 0])
            cum_hi = np.cumsum(conf_int[:, 1])
            ci_lo = self._last_price * np.exp(cum_lo)
            ci_hi = self._last_price * np.exp(cum_hi)

            return prices, ci_lo, ci_hi
        except Exception as e:
            log.warning("ARIMA forecast failed: %s — using fallback", e)
            return self._fallback_price_forecast(steps)

    # ------------------------------------------------------------------
    # GARCH internals
    # ------------------------------------------------------------------

    def _fit_garch(self, log_ret: np.ndarray):
        """Fit GARCH(1,1) on log-returns."""
        try:
            from arch import arch_model

            # Scale returns to percentage for numerical stability
            scaled = log_ret * 100.0

            t0 = time.time()
            am = arch_model(
                scaled,
                vol="Garch",
                p=GARCH_P, q=GARCH_Q,
                mean="Constant",
                dist="normal",
            )
            res = am.fit(disp="off", show_warning=False)
            elapsed = time.time() - t0
            self._garch_result = res
            log.info("GARCH(%d,%d) fit: log-lik=%.1f  (%.1fs)",
                     GARCH_P, GARCH_Q, res.loglikelihood, elapsed)
        except Exception as e:
            log.warning("GARCH fit failed: %s — using fallback", e)
            self._garch_result = None

    def _garch_forecast(self, steps: int) -> np.ndarray:
        """Forecast per-step volatility from GARCH model."""
        try:
            fc = self._garch_result.forecast(horizon=steps)
            # variance forecasts — shape: (1, steps) or similar
            var_forecast = fc.variance.values[-1, :]  # last row = from end of sample
            # Convert back from %-squared to decimal
            vol = np.sqrt(var_forecast) / 100.0
            # Sanity clamp: 0.01% to 5% per bar
            vol = np.clip(vol, 0.0001, 0.05)
            return vol
        except Exception as e:
            log.warning("GARCH forecast failed: %s — using fallback", e)
            return self._fallback_vol_forecast(steps)

    # ------------------------------------------------------------------
    # Fallbacks (graceful degradation)
    # ------------------------------------------------------------------

    def _fallback_price_forecast(self, steps: int):
        """Simple random walk with drift — used when ARIMA fails."""
        mu = self._hist_mean_ret
        sigma = self._hist_vol
        prices = np.empty(steps)
        ci_lo = np.empty(steps)
        ci_hi = np.empty(steps)
        p = self._last_price
        for s in range(steps):
            p_next = p * np.exp(mu)
            spread = p * sigma * np.sqrt(s + 1) * 1.96  # 95% CI
            prices[s] = p_next
            ci_lo[s] = p_next - spread
            ci_hi[s] = p_next + spread
            p = p_next
        return prices, ci_lo, ci_hi

    def _fallback_vol_forecast(self, steps: int) -> np.ndarray:
        """Constant historical volatility — used when GARCH fails."""
        return np.full(steps, self._hist_vol)


# ---------------------------------------------------------------------------
# Module-level singleton for convenience
# ---------------------------------------------------------------------------

_forecaster: StatForecaster | None = None


def get_forecaster() -> StatForecaster:
    """Return the shared StatForecaster instance."""
    global _forecaster
    if _forecaster is None:
        _forecaster = StatForecaster()
    return _forecaster


if __name__ == "__main__":
    # Quick smoke test with synthetic data
    np.random.seed(42)
    n = 500
    drift = 0.0002
    vol = 0.01
    log_ret = np.random.normal(drift, vol, n)
    prices = 3300 * np.exp(np.cumsum(log_ret))

    sf = StatForecaster()
    sf.fit(prices, force=True)

    fc_prices, lo, hi = sf.forecast_prices(10)
    fc_vol = sf.forecast_volatility(10)

    print(f"Last price: {sf.last_price:,.2f}")
    print(f"ARIMA order: {sf.arima_order}")
    print(f"Status: {sf.status_dict()}")
    print()
    for i in range(10):
        print(f"  H+{i+1:2d}  price={fc_prices[i]:,.2f}  "
              f"CI=[{lo[i]:,.2f}, {hi[i]:,.2f}]  "
              f"vol={fc_vol[i]*100:.3f}%")
