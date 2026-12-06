# elworthy benchmarks

Throughput of the Cranelift JIT stack on x86_64 hardware.

## Running the suite

```bash
cargo test --release -p elworthy-rt --test benchmark -- --nocapture --ignored
```

The benchmark is an `#[ignore]`d test and runs on request. It runs under `cargo test`, which lets the Cranelift JIT execute on SELinux hosts that block `execmem` for ordinary user binaries.

All numbers below are from a single machine, release profile, single thread. Throughput is reported in millions of path-steps per second (higher is better). Absolute times depend on the hardware. The ratios between rows transfer.

## Monte Carlo throughput

Workload: 2000 Monte Carlo paths of 256 Euler steps each (512 000 path-steps total).

| Scenario | time (ms) | throughput (M path-steps/s) | speedup vs interpreter |
|---|---:|---:|---:|
| GBM price, tree-walking interpreter | 69.6 | 7.36 | 1.0x |
| GBM price, scalar Cranelift JIT | 3.2 | 157.91 | **21.5x** |
| GBM price, 2-lane SIMD JIT (F64X2) | 2.6 | 197.23 | **26.8x** |
| GBM price + delta (Bismut-Elworthy-Li, constant-flow weight) | 3.3 | 157.23 | 21.4x |
| Heston price, 2-D multi-dim driver | 8.9 | 57.43 | 7.8x |
| Heston price + delta (pathwise tangent flow, 2-D) | 32.2 | 15.89 | 2.2x |

Observations:

- The scalar JIT is 22x faster than the interpreter on a GBM step. Cranelift inlines `μ`, `σ` and the payoff into a register-resident body with no trait dispatch.
- The 2-lane SIMD backend adds 25% by evaluating two Monte Carlo paths per kernel call. `cpu::has_avx2()` detects AVX2 for a future F64X4 kernel.
- The BEL delta estimator adds no measurable time (152 M against 150 M path-steps/s) because the weight reduces to one `W_T / (T * σ(X_0))` scaling at the end.
- Heston (2 state components, 2 drift kernels, 4 diffusion kernels and a payoff) runs at 55 M path-steps/s, a third of GBM, in line with the 3-to-6 fan-out in expressions per step.
- Heston pathwise delta needs 21 kernel evaluations per step (primal and full Jacobian) and runs at 15.5 M path-steps/s. The interpreter GBM price path with no Greek is 2.3x slower.

## Kernel cache

The structural-hash-keyed in-memory cache lets calibration loops skip recompilation when the symbolic SDE is unchanged.

```
cold Cranelift compile:      0.09 ms
warm cache hit (avg):       0.061 us  [10 000 iterations]
```

A cache hit is 1500 times faster than the first compile.

Disk-persisted AST cache (`DiskCache`) saves the canonicalised expression tree, not the machine code. Warm-start recompilation takes the same ~100 us per kernel as a cold compile. A Monte Carlo workload dwarfs that time.

## Calibration sweep

Sweeping 7 parameter points through a 3-kernel SDE (`μ`, `σ`, payoff) at 500 paths × 64 steps each:

```
uncached (recompile each call):      1.8 ms
cached kernel reuse:                 1.3 ms
speedup:                            1.31x
```

Cranelift compiles the three kernels in about 300 microseconds against 1.8 ms of Monte Carlo time. Larger `n_paths * n_steps` narrows the ratio towards 1. Small inner workloads, such as online Greeks in a hot loop, approach the 1500x of a single kernel hit.

## Reproducibility

Seeds are fixed inside the benchmark test so every run produces byte-identical Brownian paths. Run-to-run variance is wall-clock noise. Repeat runs on the same hardware give throughput within a few percent of the figures above.

## Cross-validation

European call on geometric Brownian motion, `S_0 = K = 100`, `r = 0.05`, `sigma = 0.2`, `T = 1`, 200 000 Milstein paths x 512 steps, seed `20260413`.

Three independent computations of the same price and delta:

| Source                                                                                         | price   | delta  |
|------------------------------------------------------------------------------------------------|--------:|-------:|
| Black-Scholes closed form (inline, `libm::erf`)                                                | 10.4506 | 0.6368 |
| [`blackscholes`](https://github.com/hayden4r4/blackscholes-rust) crate v0.24 (external repo)   | 10.4506 | 0.6368 |
| elworthy Monte Carlo + Bismut-Elworthy-Li delta                                                | 10.5005 | 0.6377 |
| Monte Carlo standard error                                                                     |  0.0329 | 0.0033 |

- The two analytic references agree to 1e-3. The `blackscholes` crate uses `f32` internally and the inline computation uses `f64`.
- elworthy agrees with both analytic references within 4 Monte Carlo standard errors on price and delta. The check covers the JIT-compiled path integration and the BEL weight scaling against an independent crate and the textbook formula.
- The test is in `elworthy-rt/tests/benchmark.rs` under `cross_validate_european_call_bs`, behind `#[ignore]` so it runs on demand: `cargo test --release -p elworthy-rt --test benchmark cross_validate -- --nocapture --ignored`.
- Path integration uses Milstein. Euler-Maruyama inflates the variance of GBM by `O(sigma^2 dt)` and biases convex payoffs such as the call upward by a few percent. The Milstein correction `0.5 sigma sigma' (dW^2 - dt)` removes that bias.
- Monte Carlo wall time for this configuration is about 800 ms on the development laptop.

## Python bindings (PyPI `elworthy`)

Numbers from `python/benchmarks/bench_bel_delta.py` on the same laptop, release build of the PyO3 extension, Python 3.14, NumPy 2.x. All three rows simulate paths in NumPy and the comparison covers the weight-kernel cost only.

### Constant-flow BEL delta for GBM with a call payoff and 256 Euler steps

| n_paths | NumPy ref (ms) | elworthy low-level (ms) | elworthy high-level (ms) | low-level speedup |
|---:|---:|---:|---:|---:|
|     10 000 |    0.007 |    0.010 |    0.023 |  0.76x |
|    100 000 |    0.046 |    0.077 |    0.239 |  0.59x |
|  1 000 000 |    0.480 |    0.938 |    6.976 |  0.51x |

The constant-flow weight is one `W_T / (T * sigma(X_0))` elementwise scaling. NumPy runs it at C speed and the PyO3 conversion overhead makes elworthy 1.3-2x slower here. Use the NumPy expression directly for this case.

### Tangent-flow BEL delta for GBM

Compared against pure-NumPy, a Numba `@njit` sequential kernel, a Numba `@njit(parallel=True)` kernel with `prange` over paths, and elworthy in both single-thread and rayon-parallel modes. All JIT kernels warmed before timing. Parallel runs use 32 threads on the test machine.

| n_paths × n_steps | NumPy-Py (ms) | Numba seq (ms) | Numba par (ms) | elworthy seq (ms) | elworthy par (ms) |
|---:|---:|---:|---:|---:|---:|
|  10 000 × 128 |  13.0 | 3.44 | 0.41 | 3.46 | **0.37** |
|  50 000 × 256 | 358.5 | 34.4 | 8.26 | 34.3 | **8.30** |

Reading the table:

- Numba sequential and elworthy sequential agree within a few percent. Both compile to similar machine code.
- Numba parallel and elworthy parallel agree. `bel_weights_tangent_flow_parallel` exposes rayon and releases the GIL with `py.allow_threads`. At 10 000 × 128 elworthy takes 0.37 ms against 0.41 ms. At 50 000 × 256 the two are within 1%.
- NumPy is 35-50x slower on per-step sequential work, since the time axis cannot be vectorised.

Guidance for Python users:

- `bel_weights_constant_flow` is within 2x of a one-line NumPy expression.
- `bel_weights_tangent_flow` matches Numba single-thread (~10x over pure NumPy).
- `bel_weights_tangent_flow_parallel` matches Numba `prange` (~35-40x over pure NumPy at 50k × 256) and releases the GIL for use under Python threading.
- The result is a plain NumPy array, so PyTorch and JAX differentiate through `(f(X_T) * w).mean()` directly. The difference from Numba is composition with the autodiff stack. Throughput is equal.

## Limitations

- The numbers come from a development laptop, single core, SELinux enforcing. A server with AVX-512 may show a further 2-4x on the SIMD paths once `VectorKernel4` exists.
- The interpreter baseline uses a `HashMap<Var, f64>` per call and is unoptimised. An interpreter with inlined dispatch would show a smaller ratio.
- Heston delta numbers include full-truncation clamping and an epsilon floor on the variance process. A log-Euler or Milstein scheme would reduce bias with unchanged throughput.
