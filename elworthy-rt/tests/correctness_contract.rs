use elworthy_expr::Expr;
use elworthy_rt::*;
use rand::{distributions::Distribution, SeedableRng};
use rand_distr::StandardNormal;
use rand_xoshiro::Xoshiro256PlusPlus;
#[test]
fn simultaneous_multi_state_step_and_tangent() {
    let sde = MultiSde {
        mu: vec![Expr::c(1.0), Expr::c(0.0)],
        sigma: vec![vec![Expr::c(0.0)], vec![Expr::state(0)]],
        payoff: Expr::state(1),
        nonneg_state: vec![],
    };
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(99);
    let z: f64 = StandardNormal.sample(&mut rng);
    let p = euler_multi_jit(&sde, &[], &[2.0, 3.0], 1.0, 1, 1, 99).unwrap();
    let d = euler_multi_jit_pathwise_delta(&sde, 0, &[], &[2.0, 3.0], 1.0, 1, 1, 99).unwrap();
    assert_eq!(p.mean, 3.0 + 2.0 * z);
    assert_eq!(d.price.mean, p.mean);
    assert_eq!(d.delta.mean, z);
}
#[test]
fn projection_derivative_matches_projected_primal() {
    let sde = MultiSde {
        mu: vec![Expr::c(-10.0)],
        sigma: vec![vec![Expr::c(0.0)]],
        payoff: Expr::state(0),
        nonneg_state: vec![0],
    };
    let p = euler_multi_jit(&sde, &[], &[1.0], 1.0, 1, 1, 1).unwrap();
    let d = euler_multi_jit_pathwise_delta(&sde, 0, &[], &[1.0], 1.0, 1, 1, 1).unwrap();
    assert_eq!(p.mean, 1e-10);
    assert_eq!(d.price.mean, p.mean);
    assert_eq!(d.delta.mean, 0.0);
}
#[test]
fn explicit_payoff_parameter_derivative_and_interpreter() {
    let z = Expr::c(0.0);
    let f = Expr::state(0) + Expr::param(0);
    let p = euler_scalar_jit_param_greek(&z, &z, &f, 0, &[5.0], 2.0, 1.0, 1, 2, 7).unwrap();
    let i = euler_scalar_interp(&z, &z, &f, &[5.0], 2.0, 1.0, 1, 2, 7);
    assert_eq!(p.price.mean, 7.0);
    assert_eq!(i.mean, 7.0);
    assert_eq!(p.param_greek.mean, 1.0);
}
#[test]
fn gbm_score_exact_terminal_single_step() {
    let (r, sigma, t, x0): (f64, f64, f64, f64) = (0.1, 0.6, 2.0, 3.0);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(41);
    let z: f64 = StandardNormal.sample(&mut rng);
    let w = t.sqrt() * z;
    let want = x0 * ((r - 0.5 * sigma * sigma) * t + sigma * w).exp();
    let est = gbm_malliavin_param_greek(&Expr::state(0), 0, &[r, sigma], x0, t, 1, 1, 41).unwrap();
    assert_eq!(est.price.mean, want);
    assert_eq!(est.param_greek.mean, want * (w / sigma));
    assert!(est.price.stderr.is_nan());
    assert!(gbm_malliavin_param_greek(&Expr::param(0), 0, &[r, sigma], x0, t, 1, 1, 41).is_err());
}
