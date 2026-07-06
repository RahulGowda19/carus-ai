// garch.cpp — Fast GARCH(1,1) fitting via maximum likelihood.
//
// Replaces Python `arch` library for real-time volatility estimation.
// Uses a simple gradient-free optimizer (Brent's method per parameter)
// sufficient for GARCH(1,1) convergence on 100-800 bar windows.
//
// extern "C" API is called from pybind_module.cpp and the Python fallback.

#include <cmath>
#include <cstring>
#include <algorithm>
#include <vector>
#include <stdexcept>

// ── Log-likelihood for GARCH(1,1) ─────────────────────────────────────────

/// Compute negative log-likelihood of GARCH(1,1) given parameters.
/// omega > 0, alpha >= 0, beta >= 0, alpha + beta < 1 (stationarity).
static double garch_nll(const double* returns, int n,
                         double omega, double alpha, double beta) {
    if (omega <= 0 || alpha < 0 || beta < 0 || alpha + beta >= 1.0)
        return 1e18; // infeasible

    // Initialise sigma^2 with unconditional variance
    double var_uncond = omega / (1.0 - alpha - beta);
    double h = var_uncond;
    double nll = 0.0;

    for (int t = 0; t < n; ++t) {
        double e2 = returns[t] * returns[t];
        h = omega + alpha * e2 + beta * h;
        if (h <= 0) return 1e18;
        nll += std::log(h) + e2 / h;
    }
    return 0.5 * nll;
}

// ── Bounded golden-section search (1-D) ──────────────────────────────────

/// Minimise f(x) in [lo, hi] to tolerance tol.
template <typename Func>
static double golden_section(Func f, double lo, double hi, int max_iter = 200) {
    const double phi = (std::sqrt(5.0) - 1.0) / 2.0;
    double a = lo, b = hi;
    double x1 = b - phi * (b - a);
    double x2 = a + phi * (b - a);
    double f1 = f(x1), f2 = f(x2);
    for (int i = 0; i < max_iter && (b - a) > 1e-8; ++i) {
        if (f1 < f2) { b = x2; x2 = x1; f2 = f1; x1 = b - phi*(b-a); f1 = f(x1); }
        else         { a = x1; x1 = x2; f1 = f2; x2 = a + phi*(b-a); f2 = f(x2); }
    }
    return 0.5 * (a + b);
}

// ── Coordinate-descent GARCH(1,1) fit ─────────────────────────────────────

/// Returns {omega, alpha, beta, sigma_last}.
static void fit_garch11(const double* returns, int n,
                         double& omega_out, double& alpha_out,
                         double& beta_out, double& sigma_last_out) {
    if (n < 10) {
        omega_out = 1e-6; alpha_out = 0.1; beta_out = 0.8;
        sigma_last_out = 1e-3;
        return;
    }

    // Initial estimates: method-of-moments
    double mean_e2 = 0.0;
    for (int i = 0; i < n; ++i) mean_e2 += returns[i] * returns[i];
    mean_e2 /= n;

    double omega = mean_e2 * 0.05;
    double alpha = 0.10;
    double beta  = 0.85;

    // Coordinate descent
    const int outer_iter = 40;
    for (int iter = 0; iter < outer_iter; ++iter) {
        // Optimise omega
        omega = golden_section([&](double w){ return garch_nll(returns, n, w, alpha, beta); },
                               1e-10, mean_e2 * 0.5);
        // Optimise alpha
        double max_alpha = std::max(1e-8, 0.995 - beta);
        alpha = golden_section([&](double a){ return garch_nll(returns, n, omega, a, beta); },
                               1e-8, max_alpha);
        // Optimise beta
        double max_beta = std::max(1e-8, 0.995 - alpha);
        beta = golden_section([&](double b){ return garch_nll(returns, n, omega, alpha, b); },
                              1e-8, max_beta);
    }

    // Clamp for numerical safety
    omega = std::max(omega, 1e-12);
    alpha = std::max(alpha, 1e-6);
    beta  = std::max(beta,  1e-6);
    if (alpha + beta >= 1.0) { alpha *= 0.9; beta *= 0.9; }

    // Compute last conditional sigma
    double var_uncond = omega / (1.0 - alpha - beta);

    omega_out = omega;
    alpha_out = alpha;
    beta_out  = beta;
    double h = var_uncond;
    for (int t = 0; t < n; ++t) {
        double e2 = returns[t] * returns[t];
        h = omega + alpha * e2 + beta * h;
    }
    sigma_last_out = std::sqrt(std::max(h, 1e-20));
}

// ── Multi-step volatility forecast ────────────────────────────────────────

/// Forecast `steps` conditional standard deviations from the fitted GARCH.
static void garch_forecast_sigma(double omega, double alpha, double beta,
                                  double sigma_last,
                                  double* out_sigma, int steps) {
    double h = sigma_last * sigma_last;
    for (int s = 0; s < steps; ++s) {
        h = omega + (alpha + beta) * h;  // GARCH(1,1) multi-step: mean-reverting
        h = std::max(h, 1e-20);
        out_sigma[s] = std::sqrt(h);
    }
}

// ═════════════════════════════════════════════════════════════════════════════
// extern "C" flat API
// ═════════════════════════════════════════════════════════════════════════════
extern "C" {

/// Fit GARCH(1,1) to `n` log-returns.
/// Writes {omega, alpha, beta, sigma_last} into out[0..3].
void cc_fit_garch(const double* returns, int n, double* out) {
    double omega, alpha, beta, sigma_last;
    fit_garch11(returns, n, omega, alpha, beta, sigma_last);
    out[0] = omega;
    out[1] = alpha;
    out[2] = beta;
    out[3] = sigma_last;
}

/// Forecast `steps` conditional sigmas using pre-fitted GARCH parameters.
/// out_sigma must be pre-allocated of length `steps`.
void cc_garch_forecast(double omega, double alpha, double beta,
                        double sigma_last,
                        double* out_sigma, int steps) {
    garch_forecast_sigma(omega, alpha, beta, sigma_last, out_sigma, steps);
}

} // extern "C"
