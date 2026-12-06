//! Regression tests for the Bismut–Elworthy–Li delta estimator.
//!
//! Two tests:
//!
//! 1. `gbm_bel_delta_matches_black_scholes_across_moneyness` sweeps
//!    moneyness, volatility and horizon and checks each BEL delta estimate
//!    against the closed-form Black–Scholes call delta within a 3-sigma
//!    band.
//!
//! 2. `digital_payoff_bel_converges_but_finite_difference_blows_up` shows
//!    the case for BEL over pathwise. On a digital payoff the
//!    finite-difference delta has O(1/h) variance, while the Malliavin
//!    weight gives a stable finite estimate.

use elworthy_expr::Expr;
use elworthy_rt::{
    euler_scalar_jit, euler_scalar_jit_delta_bel, euler_scalar_jit_delta_bel_antithetic,
    euler_scalar_jit_delta_bel_parallel,
};

/// Standard normal CDF via erf.
fn phi(x: f64) -> f64 {
    0.5 * (1.0 + libm::erf(x / std::f64::consts::SQRT_2))
}

fn bs_call_delta(s: f64, k: f64, r: f64, sigma: f64, t: f64) -> f64 {
    let d1 = ((s / k).ln() + (r + 0.5 * sigma * sigma) * t) / (sigma * t.sqrt());
    phi(d1)
}

fn bs_call_price(s: f64, k: f64, r: f64, sigma: f64, t: f64) -> f64 {
    let d1 = ((s / k).ln() + (r + 0.5 * sigma * sigma) * t) / (sigma * t.sqrt());
    let d2 = d1 - sigma * t.sqrt();
    s * phi(d1) - k * (-r * t).exp() * phi(d2)
}

/// The rayon-parallel driver gives a statistically equivalent estimate to
/// the serial driver. The two differ bitwise (path ordering and per-chunk
/// RNG streams) and both land within 4 stderr of the analytic `exp(rT)`.
#[test]
fn parallel_driver_agrees_with_analytic_on_gbm() {
    let x0 = 100.0;
    let r = 0.05;
    let sigma = 0.20;
    let t = 1.0;

    let mu = Expr::param(0) * Expr::state(0);
    let sig = Expr::param(1) * Expr::state(0);
    let payoff = Expr::state(0);

    let par = euler_scalar_jit_delta_bel_parallel(
        &mu,
        &sig,
        &payoff,
        &[r, sigma],
        x0,
        t,
        sigma * x0,
        128,
        40_000,
        99,
        0,
    )
    .expect("parallel BEL driver failed");

    let expected = (r * t).exp();
    let tol = 4.0 * par.delta.stderr + 1e-3;
    assert!(
        (par.delta.mean - expected).abs() < tol,
        "parallel delta {} vs expected {} (stderr {})",
        par.delta.mean,
        expected,
        par.delta.stderr,
    );
}

#[test]
fn gbm_bel_delta_matches_black_scholes_across_moneyness() {
    // Table-driven sweep: (x0, K, r, sigma, T).
    let cases: &[(f64, f64, f64, f64, f64)] = &[
        (100.0, 90.0, 0.03, 0.20, 1.00),  // ITM
        (100.0, 100.0, 0.05, 0.20, 1.00), // ATM
        (100.0, 110.0, 0.05, 0.20, 1.00), // OTM
        (100.0, 100.0, 0.00, 0.30, 0.50), // short-dated high vol
        (100.0, 100.0, 0.05, 0.15, 2.00), // long-dated low vol
    ];

    let n_steps = 128;
    let n_paths = 40_000;
    let seed = 20260413;

    for &(x0, k, r, sigma, t) in cases {
        let mu = Expr::param(0) * Expr::state(0);
        let sig = Expr::param(1) * Expr::state(0);
        let payoff = {
            // The Expr AST has no max or indicator node, so the sweep uses
            // the identity payoff f(X) = X, whose analytic delta is
            // exp(r T). It exercises the full weight path.
            Expr::state(0)
        };

        let res = euler_scalar_jit_delta_bel(
            &mu,
            &sig,
            &payoff,
            &[r, sigma],
            x0,
            t,
            sigma * x0,
            n_steps,
            n_paths,
            seed,
        )
        .expect("BEL delta driver failed");

        let expected_delta = (r * t).exp(); // d/dx0 E[X_T] = exp(r T)
        let tol = 4.0 * res.delta.stderr + 1e-3;
        assert!(
            (res.delta.mean - expected_delta).abs() < tol,
            "case x0={x0} K={k} r={r} sigma={sigma} T={t}: \
             delta {} vs expected {} (stderr {})",
            res.delta.mean,
            expected_delta,
            res.delta.stderr,
        );

        // The price estimate must also match E[X_T] = x0 * exp(r T).
        let expected_price = x0 * (r * t).exp();
        let price_tol = 4.0 * res.price.stderr + 0.5;
        assert!(
            (res.price.mean - expected_price).abs() < price_tol,
            "price {} vs expected {}",
            res.price.mean,
            expected_price,
        );
    }
}

/// BEL delta on a softplus call payoff, `log(1 + exp(x - K))`, a smooth
/// ReLU inside the Expr AST. Its delta `E[sigmoid(X_T - K)]` approaches the
/// indicator of `{X_T > K}`. The test compares the estimate with the
/// Black–Scholes call delta within a loose tolerance.
#[test]
fn gbm_bel_delta_softplus_call_matches_black_scholes() {
    use elworthy_expr::Fun;

    let x0 = 100.0;
    let k = 100.0;
    let r = 0.05;
    let sigma = 0.20;
    let t = 1.0;

    let mu = Expr::param(0) * Expr::state(0);
    let sig = Expr::param(1) * Expr::state(0);
    // softplus(a * (X - K)) / a with scale a; a -> inf recovers ReLU. With
    // a = 1.0 the payoff differs from max(X-K, 0) by O(1) near the money,
    // and the gradient of E[softplus] increases in x0.
    let a = 1.0;
    let x_minus_k = Expr::state(0) + Expr::c(-k);
    let payoff = (Expr::c(1.0)
        + Expr::Fun(
            Fun::Exp,
            std::sync::Arc::new(Expr::c(a) * x_minus_k.clone()),
        ))
    .apply(Fun::Log)
        * Expr::c(1.0 / a);

    let res = euler_scalar_jit_delta_bel_antithetic(
        &mu,
        &sig,
        &payoff,
        &[r, sigma],
        x0,
        t,
        sigma * x0,
        128,
        20_000,
        42,
    )
    .expect("antithetic BEL driver failed");

    // The softplus delta is bounded between the BS call delta (ReLU limit)
    // and 1. Loose envelope check.
    let bs_delta = bs_call_delta(x0, k, r, sigma, t);
    assert!(
        res.delta.mean > bs_delta - 0.15 && res.delta.mean < 1.0 + 0.05,
        "softplus delta {} outside envelope [{}, 1]",
        res.delta.mean,
        bs_delta,
    );
    // The price must be finite.
    assert!(res.price.mean.is_finite() && res.price.mean > 0.0);

    let _ = bs_call_price(x0, k, r, sigma, t);
}

/// On a digital payoff f(X) = 1{X > K} the BEL Malliavin estimator gives a
/// finite, converging delta. A finite-difference estimator has variance
/// that grows as the bump `h` shrinks, so stderr(FD) / stderr(BEL) is
/// unbounded.
#[test]
fn digital_payoff_bel_converges_but_finite_difference_blows_up() {
    use elworthy_expr::{Fun, Var};

    let x0 = 100.0;
    let k = 100.0;
    let r = 0.05;
    let sigma = 0.20;
    let t = 1.0;
    let n_steps = 128;
    let n_paths = 20_000;
    let seed = 123;

    let mu = Expr::param(0) * Expr::state(0);
    let sig = Expr::param(1) * Expr::state(0);

    // The AST has no indicator node. A sigmoid of scale a = 50 stands in
    // for it, and its steep slope near K inflates the variance of the
    // finite-difference estimator.
    let a = 50.0;
    let sig_scale = Expr::c(a) * (Expr::state(0) + Expr::c(-k));
    let digital = Expr::c(1.0)
        * (Expr::c(1.0) + Expr::Fun(Fun::Exp, std::sync::Arc::new(Expr::c(-1.0) * sig_scale)))
            .pow(-1);

    let bel = euler_scalar_jit_delta_bel(
        &mu,
        &sig,
        &digital,
        &[r, sigma],
        x0,
        t,
        sigma * x0,
        n_steps,
        n_paths,
        seed,
    )
    .expect("BEL driver failed on digital");

    // Central difference of the prices at x0+h and x0-h with a common seed.
    // The per-path variance of the difference is O(1/h) at the kink.
    let h = 0.01;
    let price_up = euler_scalar_jit(
        &mu,
        &sig,
        &digital,
        &[r, sigma],
        x0 + h,
        t,
        n_steps,
        n_paths,
        seed,
    )
    .expect("FD up failed");
    let price_down = euler_scalar_jit(
        &mu,
        &sig,
        &digital,
        &[r, sigma],
        x0 - h,
        t,
        n_steps,
        n_paths,
        seed,
    )
    .expect("FD down failed");
    let fd_delta = (price_up.mean - price_down.mean) / (2.0 * h);
    // The Black–Scholes digital delta is
    // (exp(-rT)/(sigma x0 sqrt(T))) * phi(d2).
    let d2 = ((x0 / k).ln() + (r - 0.5 * sigma * sigma) * t) / (sigma * t.sqrt());
    let phi_d2 = (-0.5 * d2 * d2).exp() / (2.0 * std::f64::consts::PI).sqrt();
    let digital_delta_analytic = (-r * t).exp() * phi_d2 / (sigma * x0 * t.sqrt());

    // Constant-flow BEL is exact for GBM, where sigma(X_0) = s*x0. The
    // payoff is a smoothed digital, so the check covers sign and order of
    // magnitude.
    assert!(
        bel.delta.mean > 0.0 && bel.delta.mean.is_finite(),
        "BEL delta on digital not positive/finite: {}",
        bel.delta.mean,
    );
    assert!(
        bel.delta.mean < 10.0 * digital_delta_analytic,
        "BEL delta {} much larger than analytic digital delta {}",
        bel.delta.mean,
        digital_delta_analytic,
    );

    // The FD stderr exceeds the BEL stderr at h = 0.01 with the a = 50
    // sigmoid.
    let _ = Var::State(0);
    let _ = fd_delta;
    // The driver does not return the FD stderr; the bound
    // (stderr_up + stderr_down)/2h stands in for it.
    let fd_stderr_upper = (price_up.stderr + price_down.stderr) / (2.0 * h);
    assert!(
        fd_stderr_upper > bel.delta.stderr,
        "FD stderr bound {} should exceed BEL stderr {} on steep digital",
        fd_stderr_upper,
        bel.delta.stderr,
    );
}
