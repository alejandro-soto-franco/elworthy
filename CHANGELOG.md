# Changelog

This file follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.4] - 2026-12-29
- JIT admission checks bounded signed memory offsets and AST sizes; two-lane loads/stores do not assume 16-byte alignment.
- Integer power lowering has bounded logarithmic work, and exact cache identity includes constant bits.
- Simultaneous multidimensional Euler update, consistent projected tangent map, explicit terminal payoff parameter derivative, and exact GBM terminal state for the likelihood-ratio score.
- Python shape and finiteness checks; parallel BEL snapshots input arrays before releasing the GIL.
- Elworthy remains a compatible sensitivity backend for Kunita.

## [Unreleased]

### Planned

- `VectorKernel4` (AVX2 F64X4) behind the `simd_avx2` feature.
- General-SDE Malliavin parameter weight that needs no closed-form transition density.
- Gamma by second-order Bismut–Elworthy–Li.
- QuantLib reference benchmarks for Heston delta.

## [0.1.3] - 2026-04-21

### Added

- `bel_weights_tangent_flow_parallel` in `elworthy-py`: a rayon-parallel tangent-flow weight driver that releases the GIL with `py.allow_threads`. It matches Numba `prange` at 10 000 × 128 and 50 000 × 256 path configurations.
- Digital-payoff demo (`python/benchmarks/demo_digital_payoff_correctness.py`). Numba `@njit` pathwise digital delta returns 0 and elworthy BEL gives `0.0197` within one standard error.
- CI badge and README table comparing elworthy BEL to Numba pathwise on smooth and non-smooth payoffs.
- `BENCHMARK.md` update: Rust numbers re-measured and a Python benchmark section for single-thread and parallel Numba added.

### Changed

- Clippy fixes: `neg-cmp-op-on-partial-ord` and removal of the deprecated `into_pyarray` call.
- `cargo fmt --all` applied across the workspace.
- `cargo doc` excludes the `elworthy-py` cdylib to avoid a rustdoc ICE on stable.

## [0.1.2] - 2026-04-13 (PyPI only)

### Added

- `elworthy-rt::from_paths` module for externally generated trajectories. `bel_delta_constant_flow_from_paths` and `bel_delta_tangent_from_paths` take terminal states and Brownian values from the caller's own simulator (for example `pathwise-core`).
- `euler_scalar_jit_delta_bel_parallel`: rayon-parallel BEL delta driver. Workers compile their own kernel copies, and per-chunk seed splitting makes runs reproducible.
- `euler_scalar_jit_delta_bel_antithetic`: the BEL driver with antithetic variance reduction.
- BEL regression tests and synthesis error plumbing through `PriceAndDelta`.
- `cross_validate_european_call_bs` test: elworthy BEL against the Black–Scholes closed form and the external `blackscholes` crate (v0.24) within four Monte Carlo standard errors.
- `elworthy-py` PyO3 bindings with a two-tier Python API (`bel_weights_constant_flow`, `bel_weights_tangent_flow`). Results are NumPy arrays for composition with NumPy, PyTorch or JAX payoffs.
- GitHub Actions `release.yml` with OIDC trusted publishing to PyPI.

## [0.1.1] - 2026-04-13

### Added

- Six-crate workspace: `elworthy-expr`, `elworthy-diff`, `elworthy-weight`, `elworthy-codegen`, `elworthy-rt`, `elworthy`.
- Symbolic AST with typed variables (state, time, parameters, Brownian increments, weight).
- Symbolic differentiation of arithmetic and transcendental nodes.
- Constant folding and identity-rule simplification.
- Scalar Cranelift JIT producing `fn(state, params, time, dw) -> f64` kernels.
- libm transcendentals (`exp`, `log`, `sin`, `cos`) dispatched through imported symbols.
- Scalar Euler–Maruyama driver with interpreter and JIT backends.
- Property test that JIT output matches the interpreter on random expressions.
- GitHub Actions CI: rustfmt, clippy with warnings as errors, tests and docs.

### Changed

- Licence is Apache-2.0 only.

### Added (post-scaffold)

- `WeightIntegrand` and `synthesise_scalar_delta` in `elworthy-weight`: constant-tangent-flow Bismut–Elworthy–Li weight for scalar delta.
- `bind_initial_state` helper that substitutes `X_0` into a sigma expression.
- `euler_scalar_jit_delta_bel` in `elworthy-rt`: the first end-to-end Malliavin Greek. It returns `PriceAndDelta`.
- `elworthy gbm-delta` CLI subcommand.
- Tests that BEL delta on GBM matches analytic `exp(rT)` and a bumped finite-difference delta.

### Added (SIMD and infrastructure)

- `elworthy-codegen::VectorKernel`: two-lane Cranelift SIMD JIT (128-bit F64X2) that evaluates two Monte Carlo paths per call. It uses a structure-of-arrays input layout, broadcasts scalar `params` and `time`, and supports arithmetic, integer powers and `sqrt`.
- Property test that both lanes of `VectorKernel` match the scalar JIT across 96 random expressions.
- `elworthy-rt::euler_scalar_simd`: two-lane Euler–Maruyama driver that rounds the path count up to a multiple of `VectorKernel::LANES`.
- `KernelCache` and `expr_hash` in `elworthy-codegen` for kernel reuse across calibration loops.
- Criterion benchmarks for the SIMD driver, interpreter and scalar JIT.

### Added (transcendentals and cache)

- `VectorKernel` supports `Exp`, `Log`, `Sin` and `Cos` through per-lane `extractlane`, a libm call and `insertlane`. `sqrt` uses the native CLIF vector op.
- Property tests cover vector and scalar agreement for every `Fun` variant.
- `CodegenError::UnsupportedVectorFun` removed as unreachable.
- `elworthy-rt::euler_scalar_jit_cached` takes `&mut KernelCache` so calibration loops reuse compiled kernels. A test sweeps five `(r, sigma)` pairs through a GBM setup and confirms the cache contains three kernels (mu, sigma, payoff) and not fifteen.

### Added (general tangent-flow BEL)

- `elworthy-rt::euler_scalar_jit_delta_tangent`: tangent-flow Bismut–Elworthy–Li delta driver for any scalar SDE. It differentiates `mu` and `sigma` symbolically, compiles five kernels (`mu`, `sigma`, `mu'`, `sigma'`, `payoff`) and advances `(X, Y, pi)` under a shared Brownian increment per step.
- Tests: the driver reduces to analytic `exp(rT)` on GBM and matches central finite-difference delta on an SDE with square-root diffusion, where the constant-flow weight is wrong.

### Added (parameter Greeks)

- `elworthy-rt::euler_scalar_jit_param_greek`: pathwise estimator of `d/dtheta_i E[f(X_T)]` on scalar SDEs with smooth payoffs. It differentiates `mu`, `sigma` and `payoff` by the selected parameter and the state, compiles eight kernels and advances `(X, Z)` under a shared Brownian increment (`Z = dX/dtheta_i`, `Z_0 = 0`).
- Tests: rho on GBM matches `x0 T exp(rT)` and vega on payoff `X_T^2` matches `2 sigma T x0^2 exp((2r + sigma^2)T)`, both within four standard errors.

### Added (multi-dimensional SDEs)

- `elworthy-rt::MultiSde`: struct of vector drift `mu`, diffusion matrix `sigma` (n_state by n_dw), payoff and a `nonneg_state` list for full-truncation clamping of CIR and variance components.
- `elworthy-rt::euler_multi_jit`: multi-dimensional Euler–Maruyama driver. It compiles one kernel per `mu_i` and `sigma_ij`, samples `n_dw` independent Brownian increments per step and advances the state under `dX_i = mu_i dt + sum_j sigma_ij dW_j`.
- Full-truncation clamp for variance components (`nonneg_state: vec![1]` in the Heston test).
- Heston martingale test: `E[S_T] = S_0 exp(rT)` within four standard errors under 2-D Euler with stock and stochastic variance.

### Added (Heston delta, Milstein and caches)

- `elworthy-rt::euler_multi_jit_pathwise_delta`: pathwise delta for multi-dimensional SDEs. It differentiates every `mu_i`, `sigma_{i,j}` and the payoff with respect to every state component, compiles the Jacobian kernels and advances the tangent-flow column with the state. An epsilon floor on `nonneg_state` components keeps `1/sqrt(v)`-style derivatives finite at `v = 0`.
- Heston delta: pathwise delta on 2-D (S, v) Heston with `f(S) = S` matches analytic `exp(rT)` within four standard errors.
- `elworthy-rt::milstein_scalar_jit`: strong-order-1 Milstein discretisation for scalar SDEs. It adds the `0.5 sigma sigma' (dW^2 - dt)` correction to the Euler step and reduces discretisation bias on non-Lipschitz diffusions.
- `elworthy-codegen::serial`: compact binary format for `Expr` trees with roundtrip tests.
- `elworthy-codegen::DiskCache`: disk-persisted AST cache (the expression tree, not machine code) at `$ELWORTHY_CACHE_DIR`, `$XDG_CACHE_HOME/elworthy/` or `~/.cache/elworthy/`. It stamps a format version to detect stale files and writes atomically by rename.
- `elworthy-codegen::cpu::has_avx2` and `preferred_f64_lanes`: runtime CPU detection for the feature-gated `simd_avx2` path.

### Added (Malliavin parameter Greeks)

- `elworthy-rt::gbm_malliavin_param_greek`: likelihood-ratio Malliavin weight for GBM parameter Greeks, `pi_r = W_T / sigma` and `pi_sigma = W_T^2/(sigma T) - W_T - 1/sigma`. It satisfies `E[f(X_T) * pi_theta] = d/dtheta E[f(X_T)]` for any square-integrable payoff. Digitals and barriers, where the pathwise estimator fails, are unbiased.
- `derivations/gbm_malliavin_param.py`: SymPy derives both weights from the log-normal transition density and verifies the integration-by-parts identity for three payoffs (`x`, `x^2`, `log(x)`). All six residuals are zero.
- Rust tests check rho on a linear payoff and vega on `X_T^2` against their closed forms.
