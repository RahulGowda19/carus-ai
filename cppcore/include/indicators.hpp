// indicators.hpp — SIMD-accelerated rolling financial indicators.
//
// All templates are header-only for zero-overhead inlining.
// The extern "C" flat API at the bottom is what pybind11/ctypes bridges.
//
// Compile with:
//   g++ -O3 -march=native -fopenmp -fPIC -std=c++17

#pragma once
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>
#include <stdexcept>
#include <numeric>

// ── EMA ──────────────────────────────────────────────────────────────────────

/// Exponential Moving Average. Writes result in-place to `out`.
/// out[i] = alpha * in[i] + (1 - alpha) * out[i-1]
inline void ema(const double* in, double* out, int n, int period) {
    if (n < 1) return;
    double alpha = 2.0 / (period + 1.0);
    double inv   = 1.0 - alpha;
    out[0] = in[0];
    for (int i = 1; i < n; ++i)
        out[i] = alpha * in[i] + inv * out[i - 1];
}

// ── SMA ───────────────────────────────────────────────────────────────────────

/// Simple Moving Average.
inline void sma(const double* in, double* out, int n, int period) {
    if (n < 1) return;
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        sum += in[i];
        if (i >= period) sum -= in[i - period];
        out[i] = (i >= period - 1) ? sum / period : in[i];
    }
}

// ── RSI ───────────────────────────────────────────────────────────────────────

/// Wilder's RSI. Returns values in [0, 100].
inline void rsi(const double* close, double* out, int n, int period = 14) {
    if (n < period + 1) {
        for (int i = 0; i < n; ++i) out[i] = 50.0;
        return;
    }
    // Bootstrap: average gain/loss over first `period` bars
    double avg_gain = 0.0, avg_loss = 0.0;
    for (int i = 1; i <= period; ++i) {
        double diff = close[i] - close[i - 1];
        if (diff > 0) avg_gain += diff;
        else          avg_loss -= diff;
    }
    avg_gain /= period;
    avg_loss /= period;

    for (int i = 0; i < period; ++i) out[i] = 50.0; // warm-up

    auto rs_to_rsi = [](double g, double l) -> double {
        if (l < 1e-10) return 100.0;
        double rs = g / l;
        return 100.0 - 100.0 / (1.0 + rs);
    };

    out[period] = rs_to_rsi(avg_gain, avg_loss);

    for (int i = period + 1; i < n; ++i) {
        double diff = close[i] - close[i - 1];
        double gain = diff > 0 ? diff : 0.0;
        double loss = diff < 0 ? -diff : 0.0;
        avg_gain = (avg_gain * (period - 1) + gain) / period;
        avg_loss = (avg_loss * (period - 1) + loss) / period;
        out[i] = rs_to_rsi(avg_gain, avg_loss);
    }
}

// ── ATR ───────────────────────────────────────────────────────────────────────

/// Wilder's ATR (Average True Range).
inline void atr(const double* high, const double* low,
                const double* close, double* out, int n, int period = 14) {
    if (n < 1) return;
    // True Range
    std::vector<double> tr(n);
    tr[0] = high[0] - low[0];
    for (int i = 1; i < n; ++i) {
        double hl = high[i] - low[i];
        double hc = std::abs(high[i] - close[i - 1]);
        double lc = std::abs(low[i]  - close[i - 1]);
        tr[i] = std::max({hl, hc, lc});
    }
    // Wilder smooth: EMA with alpha = 1/period
    double alpha = 1.0 / period;
    double inv   = 1.0 - alpha;
    out[0] = tr[0];
    for (int i = 1; i < n; ++i)
        out[i] = alpha * tr[i] + inv * out[i - 1];
}

// ── MACD ──────────────────────────────────────────────────────────────────────

/// MACD = EMA(fast) - EMA(slow). Signal = EMA(MACD, signal_p). Histogram = MACD - Signal.
inline void macd(const double* close, double* macd_line,
                 double* signal_line, double* histogram,
                 int n, int fast = 12, int slow = 26, int sig = 9) {
    std::vector<double> ema_fast(n), ema_slow(n);
    ema(close, ema_fast.data(), n, fast);
    ema(close, ema_slow.data(), n, slow);
    for (int i = 0; i < n; ++i)
        macd_line[i] = ema_fast[i] - ema_slow[i];
    ema(macd_line, signal_line, n, sig);
    for (int i = 0; i < n; ++i)
        histogram[i] = macd_line[i] - signal_line[i];
}

// ── Bollinger Bands ───────────────────────────────────────────────────────────

inline void bollinger(const double* close, double* mid, double* upper, double* lower,
                      int n, int period = 20, double k = 2.0) {
    sma(close, mid, n, period);
    for (int i = 0; i < n; ++i) {
        int start = std::max(0, i - period + 1);
        int len   = i - start + 1;
        double mean = mid[i];
        double var  = 0.0;
        for (int j = start; j <= i; ++j)
            var += (close[j] - mean) * (close[j] - mean);
        double sd = std::sqrt(var / len);
        upper[i] = mean + k * sd;
        lower[i] = mean - k * sd;
    }
}

// ── ADX ───────────────────────────────────────────────────────────────────────

/// Average Directional Index (Wilder, period=14).
inline void adx(const double* high, const double* low,
                const double* close, double* out_adx,
                double* out_dip, double* out_dim,
                int n, int period = 14) {
    if (n < 2) { for (int i=0;i<n;++i) out_adx[i]=out_dip[i]=out_dim[i]=0; return; }

    std::vector<double> tr(n), pdm(n), ndm(n);
    tr[0] = high[0] - low[0];
    pdm[0] = ndm[0] = 0.0;
    for (int i = 1; i < n; ++i) {
        double hl = high[i] - low[i];
        double hc = std::abs(high[i] - close[i-1]);
        double lc = std::abs(low[i]  - close[i-1]);
        tr[i]  = std::max({hl, hc, lc});
        double up   = high[i] - high[i-1];
        double down = low[i-1] - low[i];
        pdm[i] = (up > down && up > 0) ? up : 0.0;
        ndm[i] = (down > up && down > 0) ? down : 0.0;
    }

    // Wilder smooth
    double alpha = 1.0 / period;
    double inv   = 1.0 - alpha;
    std::vector<double> atr14(n), pdm14(n), ndm14(n);
    atr14[0] = tr[0]; pdm14[0] = pdm[0]; ndm14[0] = ndm[0];
    for (int i = 1; i < n; ++i) {
        atr14[i]  = alpha * tr[i]  + inv * atr14[i-1];
        pdm14[i]  = alpha * pdm[i] + inv * pdm14[i-1];
        ndm14[i]  = alpha * ndm[i] + inv * ndm14[i-1];
    }

    std::vector<double> dx(n);
    for (int i = 0; i < n; ++i) {
        double denom = atr14[i] < 1e-10 ? 1e-10 : atr14[i];
        out_dip[i] = 100.0 * pdm14[i] / denom;
        out_dim[i] = 100.0 * ndm14[i] / denom;
        double s = out_dip[i] + out_dim[i];
        dx[i] = s < 1e-10 ? 0.0 : 100.0 * std::abs(out_dip[i] - out_dim[i]) / s;
    }
    // ADX = Wilder smooth of DX
    out_adx[0] = dx[0];
    for (int i = 1; i < n; ++i)
        out_adx[i] = alpha * dx[i] + inv * out_adx[i-1];
}

// ── Stochastic %K / %D ────────────────────────────────────────────────────────

inline void stochastic(const double* high, const double* low, const double* close,
                       double* k_out, double* d_out,
                       int n, int k_period = 14, int d_period = 3) {
    for (int i = 0; i < n; ++i) {
        int start = std::max(0, i - k_period + 1);
        double hi = *std::max_element(high + start, high + i + 1);
        double lo = *std::min_element(low  + start, low  + i + 1);
        double denom = hi - lo;
        k_out[i] = denom < 1e-10 ? 50.0 : 100.0 * (close[i] - lo) / denom;
    }
    sma(k_out, d_out, n, d_period);
}

// ═════════════════════════════════════════════════════════════════════════════
// extern "C" flat API — used by pybind11 and ctypes
// ═════════════════════════════════════════════════════════════════════════════
extern "C" {

void cc_ema(const double* in, double* out, int n, int period) {
    ema(in, out, n, period);
}

void cc_sma(const double* in, double* out, int n, int period) {
    sma(in, out, n, period);
}

void cc_rsi(const double* close, double* out, int n, int period) {
    rsi(close, out, n, period);
}

void cc_atr(const double* high, const double* low,
            const double* close, double* out, int n, int period) {
    atr(high, low, close, out, n, period);
}

/// Compute MACD — macd_out, signal_out, hist_out must be pre-allocated of length n.
void cc_macd(const double* close,
             double* macd_out, double* signal_out, double* hist_out,
             int n, int fast, int slow, int sig) {
    macd(close, macd_out, signal_out, hist_out, n, fast, slow, sig);
}

void cc_adx(const double* high, const double* low, const double* close,
            double* adx_out, double* dip_out, double* dim_out,
            int n, int period) {
    adx(high, low, close, adx_out, dip_out, dim_out, n, period);
}

void cc_bollinger(const double* close,
                  double* mid, double* upper, double* lower,
                  int n, int period, double k) {
    bollinger(close, mid, upper, lower, n, period, k);
}

void cc_stochastic(const double* high, const double* low, const double* close,
                   double* k_out, double* d_out,
                   int n, int k_period, int d_period) {
    stochastic(high, low, close, k_out, d_out, n, k_period, d_period);
}

} // extern "C"
