# elworthy-rt

[![crates.io](https://img.shields.io/crates/v/elworthy-rt.svg)](https://crates.io/crates/elworthy-rt)
[![docs.rs](https://docs.rs/elworthy-rt/badge.svg)](https://docs.rs/elworthy-rt)

Monte Carlo runtime for elworthy: SDE integration schemes, Malliavin Greek drivers, RNG and kernel dispatch.

Part of the [elworthy](https://github.com/alejandro-soto-franco/elworthy) workspace, a Rust JIT compiler for Bismut–Elworthy–Li Monte Carlo Greeks.

## Scheme drivers

- `euler_scalar_interp` runs the tree-walking interpreter for JIT cross-checks and debugging.
- `euler_scalar_jit` and `euler_scalar_jit_cached` run Cranelift-compiled Euler–Maruyama on scalar SDEs. The cached variant reuses compiled kernels across parameter sweeps through `&mut KernelCache`.
- `milstein_scalar_jit` is the strong-order-1 Milstein scheme with the `0.5 * sigma * sigma' * (dW^2 - dt)` correction. It lowers discretisation bias on non-Lipschitz diffusions.
- `euler_scalar_simd` is the two-lane Euler driver (`f64x2`). It rounds the path count up to a multiple of `VectorKernel::LANES`.
- `euler_multi_jit` integrates SDE systems described by `MultiSde { mu, sigma, payoff, nonneg_state }` and clamps variance components by full truncation.

## Greek drivers

- `euler_scalar_jit_delta_bel` is the Bismut–Elworthy–Li delta with the constant-flow weight, exact for GBM and ABM.
- `euler_scalar_jit_delta_bel_antithetic` adds antithetic variance reduction.
- `euler_scalar_jit_delta_bel_parallel` runs on rayon. Each worker compiles its own kernel copies and seeds are stream-split for reproducibility.
- `euler_scalar_jit_delta_tangent` is the tangent-flow BEL delta for any scalar SDE. It differentiates `mu` and `sigma` symbolically and advances `(X, Y, pi)` under a shared Brownian increment.
- `euler_scalar_jit_param_greek` is the pathwise `d/dtheta_i E[f(X_T)]` for smooth payoffs on scalar SDEs.
- `euler_multi_jit_pathwise_delta` is the pathwise delta for multi-dimensional SDEs such as Heston. It compiles the full Jacobian, advances the tangent-flow column with the state and floors variance-type components at a small epsilon.
- `gbm_malliavin_param_greek` uses the likelihood-ratio weights for GBM parameter Greeks, `pi_r = W_T/sigma` and `pi_sigma = W_T^2/(sigma T) - W_T - 1/sigma`. The score is for exact terminal GBM and parameter-independent terminal payoffs; path-dependent barriers and explicit payoff parameter derivatives are outside this score method. `derivations/` has the SymPy check.

## Estimators on external paths

The `from_paths` module takes terminal states and Brownian values from the caller's own simulator, for example [`pathwise-core`](https://crates.io/crates/pathwise-core).

- `bel_delta_constant_flow_from_paths` takes `(terminal_states, brownian_terminal, payoff_closure, horizon, sigma_at_x0)` and is exact for GBM and ABM. The payoff is any `Fn(f64) -> f64`; digitals and barriers need no symbolic `Expr`.
- `bel_delta_tangent_from_paths` takes full paths, Brownian increments and closures for `sigma`, `mu'` and `sigma'`.

## Caching and CPU detection

- `Estimate { mean, stderr, n_paths }` and `PriceAndDelta` are the result types.
- `KernelCache` is in-memory and keyed by structural hash. `DiskCache` persists the AST at `$ELWORTHY_CACHE_DIR` or `$XDG_CACHE_HOME/elworthy/`.
- `cpu::has_avx2` and `preferred_f64_lanes` detect the SIMD width at runtime for the feature-gated `simd_avx2` path.

## RNG

The generator is seeded xoshiro256++ with standard-normal increments from `rand_distr`. The algorithm and the seed-splitting strategy are fixed across compiler versions, so a given `(seed, n_paths, n_steps)` yields identical Brownian paths.

## Benchmarks

```bash
cargo bench -p elworthy-rt
cargo test --release -p elworthy-rt --test benchmark -- --nocapture --ignored
```

The benchmarks compare the interpreter, scalar JIT, SIMD JIT, BEL delta and multi-dimensional Heston. [`BENCHMARK.md`](../BENCHMARK.md) lists the numbers. The JIT path needs `execmem` under SELinux `enforcing`, and the root README lists workarounds.

## Licence

Apache-2.0.
