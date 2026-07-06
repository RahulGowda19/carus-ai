// pybind_module.cpp — Python bridge for the caruscore C++ compute library.
//
// Exposes three top-level functions to Python:
//   caruscore.compute_features(df_values: np.ndarray) -> np.ndarray
//   caruscore.fit_garch(returns: np.ndarray) -> dict
//   caruscore.scan_orderflow(ohlcv: np.ndarray) -> dict
//
// Build with CMakeLists.txt:
//   cmake -B build && cmake --build build
// Then copy/symlink build/caruscore*.so into src/ or site-packages.

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include "../include/indicators.hpp"

// Forward declarations from .cpp files compiled into the same shared lib.
extern "C" {
void cc_fit_garch(const double* returns, int n, double* out);
void cc_garch_forecast(double omega, double alpha, double beta,
                        double sigma_last, double* out_sigma, int steps);
void cc_scan_orderflow(
    const double* open, const double* high,
    const double* low,  const double* close,
    double* ob_bull,    double* ob_bear,
    double* fvg_bull,   double* fvg_bear,
    double* dist_res,   double* dist_sup,
    int n, double ob_strength_pct, int kl_lookback
);
}

namespace py = pybind11;

// ── compute_features ─────────────────────────────────────────────────────────
//
// Input:  2D numpy array, shape (n_bars, 5), columns = [open, high, low, close, volume]
// Output: 2D numpy array, shape (n_bars, 12), columns =
//   [ema20, ema50, rsi14, atr14, macd, macd_signal, macd_hist,
//    bb_mid, bb_upper, bb_lower, adx, k_stoch]

py::array_t<double> compute_features(py::array_t<double, py::array::c_style | py::array::forcecast> ohlcv) {
    auto r = ohlcv.unchecked<2>();
    int n = (int)r.shape(0);
    if (r.shape(1) < 5)
        throw std::runtime_error("compute_features: expected (n, 5) array [open,high,low,close,volume]");

    // Extract columns
    std::vector<double> open_(n), high_(n), low_(n), close_(n);
    for (int i = 0; i < n; ++i) {
        open_[i]  = r(i, 0);
        high_[i]  = r(i, 1);
        low_[i]   = r(i, 2);
        close_[i] = r(i, 3);
    }

    // Output columns (12)
    const int NCOLS = 12;
    py::array_t<double> result({n, NCOLS});
    auto w = result.mutable_unchecked<2>();

    std::vector<double> tmp1(n), tmp2(n), tmp3(n);
    std::vector<double> tmp4(n), tmp5(n), tmp6(n);

    // EMA 20, 50
    ema(close_.data(), tmp1.data(), n, 20);
    ema(close_.data(), tmp2.data(), n, 50);
    for (int i = 0; i < n; ++i) { w(i, 0) = tmp1[i]; w(i, 1) = tmp2[i]; }

    // RSI 14
    rsi(close_.data(), tmp1.data(), n, 14);
    for (int i = 0; i < n; ++i) w(i, 2) = tmp1[i];

    // ATR 14
    atr(high_.data(), low_.data(), close_.data(), tmp1.data(), n, 14);
    for (int i = 0; i < n; ++i) w(i, 3) = tmp1[i];

    // MACD (12,26,9)
    macd(close_.data(), tmp1.data(), tmp2.data(), tmp3.data(), n, 12, 26, 9);
    for (int i = 0; i < n; ++i) { w(i, 4) = tmp1[i]; w(i, 5) = tmp2[i]; w(i, 6) = tmp3[i]; }

    // Bollinger Bands (20, 2)
    bollinger(close_.data(), tmp1.data(), tmp2.data(), tmp3.data(), n, 20, 2.0);
    for (int i = 0; i < n; ++i) { w(i, 7) = tmp1[i]; w(i, 8) = tmp2[i]; w(i, 9) = tmp3[i]; }

    // ADX (14) — only the ADX line
    adx(high_.data(), low_.data(), close_.data(), tmp1.data(), tmp4.data(), tmp5.data(), n, 14);
    for (int i = 0; i < n; ++i) w(i, 10) = tmp1[i];

    // Stochastic %K (14, 3)
    stochastic(high_.data(), low_.data(), close_.data(), tmp1.data(), tmp2.data(), n, 14, 3);
    for (int i = 0; i < n; ++i) w(i, 11) = tmp1[i];

    return result;
}

// ── fit_garch ─────────────────────────────────────────────────────────────────

py::dict fit_garch(py::array_t<double, py::array::c_style | py::array::forcecast> returns) {
    auto r = returns.unchecked<1>();
    int n = (int)r.shape(0);

    double out[4] = {0};
    cc_fit_garch(r.data(0), n, out);

    py::dict result;
    result["omega"]      = out[0];
    result["alpha"]      = out[1];
    result["beta"]       = out[2];
    result["sigma_last"] = out[3];
    return result;
}

// ── garch_forecast ────────────────────────────────────────────────────────────

py::array_t<double> garch_forecast(double omega, double alpha, double beta,
                                    double sigma_last, int steps) {
    py::array_t<double> out(steps);
    cc_garch_forecast(omega, alpha, beta, sigma_last, out.mutable_data(), steps);
    return out;
}

// ── scan_orderflow ────────────────────────────────────────────────────────────

py::dict scan_orderflow(
    py::array_t<double, py::array::c_style | py::array::forcecast> ohlcv,
    double ob_strength_pct = 0.001,
    int kl_lookback = 50
) {
    auto r = ohlcv.unchecked<2>();
    int n = (int)r.shape(0);
    if (r.shape(1) < 4)
        throw std::runtime_error("scan_orderflow: expected (n, 4+) array [open,high,low,close,...]");

    std::vector<double> open_(n), high_(n), low_(n), close_(n);
    for (int i = 0; i < n; ++i) {
        open_[i]  = r(i, 0);
        high_[i]  = r(i, 1);
        low_[i]   = r(i, 2);
        close_[i] = r(i, 3);
    }

    py::array_t<double> ob_bull(n), ob_bear(n), fvg_bull(n), fvg_bear(n);
    py::array_t<double> dist_res(n), dist_sup(n);

    cc_scan_orderflow(
        open_.data(), high_.data(), low_.data(), close_.data(),
        ob_bull.mutable_data(), ob_bear.mutable_data(),
        fvg_bull.mutable_data(), fvg_bear.mutable_data(),
        dist_res.mutable_data(), dist_sup.mutable_data(),
        n, ob_strength_pct, kl_lookback
    );

    py::dict result;
    result["in_bull_ob"]           = ob_bull;
    result["in_bear_ob"]           = ob_bear;
    result["bull_fvg_active"]      = fvg_bull;
    result["bear_fvg_active"]      = fvg_bear;
    result["dist_resistance_pct"]  = dist_res;
    result["dist_support_pct"]     = dist_sup;
    return result;
}

// ── Module definition ────────────────────────────────────────────────────────

PYBIND11_MODULE(caruscore, m) {
    m.doc() = R"(
caruscore — C++ compute kernel for Carus AI.

Functions
---------
compute_features(ohlcv)
    Compute 12 technical indicators from OHLCV data.
    Input:  np.ndarray shape (n, 5)  — [open, high, low, close, volume]
    Output: np.ndarray shape (n, 12) — [ema20, ema50, rsi14, atr14,
                                         macd, macd_signal, macd_hist,
                                         bb_mid, bb_upper, bb_lower, adx, k_stoch]

fit_garch(returns)
    Fit GARCH(1,1) to log-returns via coordinate descent + golden-section search.
    Input:  np.ndarray shape (n,)
    Output: dict {omega, alpha, beta, sigma_last}

garch_forecast(omega, alpha, beta, sigma_last, steps)
    Forecast `steps` conditional sigmas using fitted GARCH parameters.
    Output: np.ndarray shape (steps,)

scan_orderflow(ohlcv, ob_strength_pct=0.001, kl_lookback=50)
    Detect order blocks, FVGs, and key level distances.
    Input:  np.ndarray shape (n, 4+) — [open, high, low, close, ...]
    Output: dict of np.ndarray bitmasks / distance arrays
)";

    m.def("compute_features", &compute_features,
          py::arg("ohlcv"),
          "Compute 12 SIMD-accelerated technical indicators from OHLCV (n,5) array.");

    m.def("fit_garch", &fit_garch,
          py::arg("returns"),
          "Fit GARCH(1,1) to log-returns array. Returns {omega, alpha, beta, sigma_last}.");

    m.def("garch_forecast", &garch_forecast,
          py::arg("omega"), py::arg("alpha"), py::arg("beta"),
          py::arg("sigma_last"), py::arg("steps"),
          "Forecast conditional sigmas from fitted GARCH parameters.");

    m.def("scan_orderflow", &scan_orderflow,
          py::arg("ohlcv"),
          py::arg("ob_strength_pct") = 0.001,
          py::arg("kl_lookback") = 50,
          "Scan OBs, FVGs, and key level distances from OHLCV (n,4+) array.");
}
