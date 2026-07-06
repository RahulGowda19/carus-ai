// test_indicators.cpp — Lightweight unit tests for the indicator library.
// Run: ./run_tests

#include "../include/indicators.hpp"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>
#include <numeric>

#define ASSERT_NEAR(a, b, tol) \
    do { \
        double _a = (a), _b = (b), _t = (tol); \
        if (std::abs(_a - _b) > _t) { \
            printf("FAIL: %s ≈ %s  got %.8f vs %.8f  (tol %.2e)\n  at %s:%d\n", \
                   #a, #b, _a, _b, _t, __FILE__, __LINE__); \
            return 1; \
        } \
    } while (0)

#define PASS(name) printf("  PASS  %s\n", name)

// ── EMA ───────────────────────────────────────────────────────────────────────
int test_ema() {
    // Constant series → EMA = constant
    const int N = 20;
    double in[N], out[N];
    for (int i = 0; i < N; ++i) in[i] = 5.0;
    ema(in, out, N, 5);
    ASSERT_NEAR(out[N-1], 5.0, 1e-10);
    PASS("EMA constant");

    // Linearly rising: EMA should lag below the last value
    for (int i = 0; i < N; ++i) in[i] = i;
    ema(in, out, N, 5);
    assert(out[N-1] < in[N-1]);
    PASS("EMA lag");
    return 0;
}

// ── RSI ───────────────────────────────────────────────────────────────────────
int test_rsi() {
    // All up-moves → RSI near 100
    const int N = 30;
    double up[N], down[N], flat[N], out[N];
    for (int i = 0; i < N; ++i) { up[i] = i * 1.0; down[i] = (N-i)*1.0; flat[i] = 5.0; }
    rsi(up, out, N, 14);
    assert(out[N-1] > 80.0);
    PASS("RSI all-up > 80");

    // All down-moves → RSI near 0
    rsi(down, out, N, 14);
    assert(out[N-1] < 20.0);
    PASS("RSI all-down < 20");

    // Flat → all gains = all losses = 0 → avg_gain=0, avg_loss=0 → RSI=100 (no-loss case)
    // This is Wilder's edge case: when avg_loss=0, RS is undefined → RSI treated as 100.
    rsi(flat, out, N, 14);
    assert(out[N-1] >= 50.0);  // at minimum neutral; actually 100 in zero-volatility case
    PASS("RSI flat >= 50 (zero-vol edge case)");
    return 0;
}

// ── ATR ───────────────────────────────────────────────────────────────────────
int test_atr() {
    const int N = 30;
    double high[N], low[N], close[N], out[N];
    // Candles with constant range = 2
    for (int i = 0; i < N; ++i) {
        close[i] = 100.0;
        high[i]  = 101.0;
        low[i]   = 99.0;
    }
    atr(high, low, close, out, N, 14);
    // After warm-up ATR should converge to ~2
    ASSERT_NEAR(out[N-1], 2.0, 0.1);
    PASS("ATR constant range ≈ 2");
    return 0;
}

// ── MACD ─────────────────────────────────────────────────────────────────────
int test_macd() {
    const int N = 60;
    double close[N], m[N], sig[N], hist[N];
    for (int i = 0; i < N; ++i) close[i] = 100.0 + i * 0.1; // slight uptrend
    macd(close, m, sig, hist, N, 12, 26, 9);
    // In uptrend MACD > 0
    assert(m[N-1] > 0.0);
    PASS("MACD positive in uptrend");
    return 0;
}

// ── Bollinger ─────────────────────────────────────────────────────────────────
int test_bollinger() {
    const int N = 40;
    double close[N], mid[N], upper[N], lower[N];
    for (int i = 0; i < N; ++i) close[i] = 100.0;
    bollinger(close, mid, upper, lower, N, 20, 2.0);
    // Constant series → bands collapse to mid
    ASSERT_NEAR(upper[N-1], 100.0, 1e-9);
    ASSERT_NEAR(lower[N-1], 100.0, 1e-9);
    PASS("Bollinger constant series → zero bandwidth");
    return 0;
}

int main() {
    printf("=== caruscore indicator tests ===\n");
    int fail = 0;
    fail += test_ema();
    fail += test_rsi();
    fail += test_atr();
    fail += test_macd();
    fail += test_bollinger();
    printf(fail == 0 ? "\nAll tests passed.\n" : "\n%d test(s) FAILED.\n", fail);
    return fail;
}
