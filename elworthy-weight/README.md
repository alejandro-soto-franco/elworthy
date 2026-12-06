# elworthy-weight

[![crates.io](https://img.shields.io/crates/v/elworthy-weight.svg)](https://crates.io/crates/elworthy-weight)
[![docs.rs](https://docs.rs/elworthy-weight/badge.svg)](https://docs.rs/elworthy-weight)

Bismut-Elworthy-Li weight synthesis for elworthy.

Part of the [elworthy](https://github.com/alejandro-soto-franco/elworthy) workspace, a Rust JIT compiler for Bismut-Elworthy-Li Monte Carlo Greeks.

## Contents

For an SDE `dX = mu(X, t; theta) dt + sigma(X, t; theta) dW` and a requested Greek, the crate emits a `WeightIncrement` whose `coeff_dt` and `coeff_dw` are symbolic expressions. The Monte Carlo driver accumulates

```
pi_{k+1} = pi_k + coeff_dt * dt + coeff_dw * dW_k
```

and at terminal time `E[f(X_T) * pi]` is the unbiased Greek estimator.

## Supported Greeks

| Greek | Status |
|---|---|
| Delta, constant tangent flow (GBM, ABM) | `synthesise_scalar_delta` in this crate |
| Delta, general tangent flow (any scalar SDE) | `elworthy-rt::euler_scalar_jit_delta_tangent`, with `mu` and `sigma` differentiated symbolically at run time |
| Gamma (scalar SDE) | planned |
| Vega (scalar SDE) | planned |
| Parameter, smooth payoff | `elworthy-rt::euler_scalar_jit_param_greek`, pathwise through the tangent flow with respect to `theta_i` |
| Parameter, non-smooth payoff, GBM | `elworthy-rt::gbm_malliavin_param_greek` with likelihood-ratio weights `pi_r = W_T/sigma` and `pi_sigma = W_T^2/(sigma T) - W_T - 1/sigma`, checked in `derivations/gbm_malliavin_param.py` |
| Parameter, non-smooth payoff, general SDE | planned (tangent-flow Malliavin weight without a closed-form transition density) |
| Multi-dimensional | planned |

## Theory

For a 1-D SDE and the localisation `phi = 1/T` uniform on `[0, T]`, the Bismut-Elworthy-Li weight is

```
pi = (1 / T) * int_0^T (1 / sigma(X_s)) dW_s
```

which integrates into the per-step form above. Parameter Greeks need the tangent flow `Y_t = dX_t / d theta_i`, built by composing `elworthy-diff` with the SDE.

## References

- Fournié, Lasry, Lebuchoux, Lions, Touzi (1999). *Applications of Malliavin calculus to Monte Carlo methods in finance.* Finance and Stochastics.
- Elworthy, Li (1994). *Formulae for the derivatives of heat semigroups.* J. Funct. Anal.

## Licence

Apache-2.0.
