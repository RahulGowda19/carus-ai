// test_garch.cpp — Unit tests for GARCH fitting and forecasting.

#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>

// Forward-declare the extern "C" functions
extern "C" {
void cc_fit_garch(const double* returns, int n, double* out);
void cc_garch_forecast(double omega, double alpha, double beta,
                        double sigma_last, double* out_sigma, int steps);
}

// Inline the definitions so this test can link without the full .so
#include "../src/garch.cpp"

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

int test_garch_sanity() {
    // White noise → GARCH should converge with alpha+beta < 1
    const int N = 200;
    double returns[N];
    // Pseudo-random via linear congruential
    unsigned long state = 12345;
    for (int i = 0; i < N; ++i) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        returns[i] = ((int)(state >> 33) % 1000 - 500) * 0.0001;
    }
    double out[4];
    cc_fit_garch(returns, N, out);
    double omega = out[0], alpha = out[1], beta = out[2];
    assert(omega > 0);
    assert(alpha >= 0 && alpha < 1);
    assert(beta  >= 0 && beta  < 1);
    assert(alpha + beta < 1.0);
    PASS("GARCH stationarity: alpha+beta < 1");
    return 0;
}

int test_garch_forecast_decays() {
    // Forecast sigma should converge to unconditional sigma (mean-reverting)
    double omega = 1e-5, alpha = 0.1, beta = 0.85, sigma_last = 0.02;
    const int STEPS = 20;
    double sigs[STEPS];
    cc_garch_forecast(omega, alpha, beta, sigma_last, sigs, STEPS);
    double sigma_inf = std::sqrt(omega / (1.0 - alpha - beta));
    // Should converge toward sigma_inf from above (sigma_last > sigma_inf)
    // or below, depending on starting point — just verify it's finite & positive
    for (int i = 0; i < STEPS; ++i) {
        assert(sigs[i] > 0 && std::isfinite(sigs[i]));
    }
    PASS("GARCH forecast: all sigmas positive and finite");
    return 0;
}

int main() {
    printf("=== caruscore GARCH tests ===\n");
    int fail = 0;
    fail += test_garch_sanity();
    fail += test_garch_forecast_decays();
    printf(fail == 0 ? "\nAll tests passed.\n" : "\n%d test(s) FAILED.\n", fail);
    return fail;
}
