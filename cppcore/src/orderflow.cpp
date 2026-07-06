// orderflow.cpp — Vectorized Order Block and Fair Value Gap (FVG) scanner.
//
// Replaces Python orderflow.py for all symbols.
// Operates on raw OHLCV arrays and returns bitmask results.

#include <cmath>
#include <cstring>
#include <algorithm>
#include <vector>

// ── Order Block detection ─────────────────────────────────────────────────

/// Scan for bullish order blocks (OB): last bearish candle before a strong
/// bullish move that exceeds `strength_pct` of price.
/// Writes 1.0 into ob_bull[i] when bar i is inside an active bull OB zone.
static void scan_bull_ob(const double* open, const double* high,
                          const double* low,  const double* close,
                          double* ob_bull, int n, double strength_pct = 0.001) {
    std::memset(ob_bull, 0, n * sizeof(double));

    for (int i = 1; i < n - 1; ++i) {
        // Bearish candle at i → potential bull OB
        if (close[i] >= open[i]) continue;

        // Look ahead: does price make a strong bullish move?
        int look = std::min(n - 1, i + 5);
        double max_close = close[i];
        for (int j = i + 1; j <= look; ++j)
            max_close = std::max(max_close, close[j]);

        double move = (max_close - close[i]) / close[i];
        if (move < strength_pct) continue;

        // Mark the OB zone for current and next bars while price is in range
        double ob_hi = high[i];
        double ob_lo = low[i];
        for (int j = i; j < n; ++j) {
            if (close[j] >= ob_lo && close[j] <= ob_hi)
                ob_bull[j] = 1.0;
            // Deactivate once price closes above the zone
            if (close[j] > ob_hi) break;
        }
    }
}

/// Scan for bearish order blocks: last bullish candle before a strong decline.
static void scan_bear_ob(const double* open, const double* high,
                          const double* low,  const double* close,
                          double* ob_bear, int n, double strength_pct = 0.001) {
    std::memset(ob_bear, 0, n * sizeof(double));

    for (int i = 1; i < n - 1; ++i) {
        // Bullish candle at i → potential bear OB
        if (close[i] <= open[i]) continue;

        int look = std::min(n - 1, i + 5);
        double min_close = close[i];
        for (int j = i + 1; j <= look; ++j)
            min_close = std::min(min_close, close[j]);

        double move = (close[i] - min_close) / close[i];
        if (move < strength_pct) continue;

        double ob_hi = high[i];
        double ob_lo = low[i];
        for (int j = i; j < n; ++j) {
            if (close[j] >= ob_lo && close[j] <= ob_hi)
                ob_bear[j] = 1.0;
            if (close[j] < ob_lo) break;
        }
    }
}

// ── Fair Value Gap (FVG) detection ────────────────────────────────────────

/// Bullish FVG: gap between high[i-2] and low[i].
/// Gap is "active" while price has not filled it.
static void scan_bull_fvg(const double* high, const double* low,
                           const double* close,
                           double* fvg_bull, int n) {
    std::memset(fvg_bull, 0, n * sizeof(double));
    if (n < 3) return;

    for (int i = 2; i < n; ++i) {
        double gap_lo = high[i - 2];
        double gap_hi = low[i];
        if (gap_hi <= gap_lo) continue; // no gap

        // Mark future bars where price is inside the gap (not yet filled)
        for (int j = i; j < n; ++j) {
            if (close[j] >= gap_lo && close[j] <= gap_hi)
                fvg_bull[j] = 1.0;
            if (close[j] < gap_lo) break; // price returned below gap
        }
    }
}

/// Bearish FVG: gap between low[i-2] and high[i].
static void scan_bear_fvg(const double* high, const double* low,
                           const double* close,
                           double* fvg_bear, int n) {
    std::memset(fvg_bear, 0, n * sizeof(double));
    if (n < 3) return;

    for (int i = 2; i < n; ++i) {
        double gap_hi = low[i - 2];
        double gap_lo = high[i];
        if (gap_lo >= gap_hi) continue;

        for (int j = i; j < n; ++j) {
            if (close[j] >= gap_lo && close[j] <= gap_hi)
                fvg_bear[j] = 1.0;
            if (close[j] > gap_hi) break;
        }
    }
}

// ── Key level distance ────────────────────────────────────────────────────

/// Find the nearest swing high (resistance) and swing low (support)
/// within `lookback` bars and write the % distance from current close.
static void key_level_distance(const double* high, const double* low,
                                const double* close,
                                double* dist_res, double* dist_sup,
                                int n, int lookback = 50) {
    for (int i = 0; i < n; ++i) {
        int start = std::max(0, i - lookback);
        double res = *std::max_element(high + start, high + i + 1);
        double sup = *std::min_element(low  + start, low  + i + 1);
        double price = close[i];
        dist_res[i] = price > 0 ? (res - price) / price : 0.0;
        dist_sup[i] = price > 0 ? (price - sup) / price : 0.0;
    }
}

// ═════════════════════════════════════════════════════════════════════════════
// extern "C" flat API
// ═════════════════════════════════════════════════════════════════════════════
extern "C" {

/// Scan OBs and FVGs for a full OHLCV array.
/// All output arrays must be pre-allocated with `n` doubles.
void cc_scan_orderflow(
    const double* open, const double* high,
    const double* low,  const double* close,
    double* ob_bull,    double* ob_bear,
    double* fvg_bull,   double* fvg_bear,
    double* dist_res,   double* dist_sup,
    int n,
    double ob_strength_pct,
    int kl_lookback
) {
    scan_bull_ob(open, high, low, close, ob_bull, n, ob_strength_pct);
    scan_bear_ob(open, high, low, close, ob_bear, n, ob_strength_pct);
    scan_bull_fvg(high, low, close, fvg_bull, n);
    scan_bear_fvg(high, low, close, fvg_bear, n);
    key_level_distance(high, low, close, dist_res, dist_sup, n, kl_lookback);
}

} // extern "C"
