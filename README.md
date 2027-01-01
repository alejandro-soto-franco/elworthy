# elworthy

![Rust · Monte Carlo](https://img.shields.io/badge/Rust-Monte%20Carlo-26675f?style=flat-square)

Elworthy computes a Malliavin weight for each simulated path. In Python you can reuse those weights with different NumPy, PyTorch or JAX payoffs to estimate sensitivities without perturbing the inputs.

This is the sensitivity library used by [Kunita](https://github.com/alejandro-soto-franco/kunita). Install it with `pip install elworthy`. Existing package names still work.

[Install](#install) · [Status](#status)

<img src="docs/readme/result.png" width="610" alt="Monte Carlo estimates exceed the analytical values by 1.52 standard errors for the call price and 0.27 for delta.">

Each bar spans one standard error on either side of each estimate. The [European call test](BENCHMARK.md#cross-validation) reports the estimates and analytical values at the precision used here. [Figure source](docs/readme/result.tex)

## Sensitivity formula

The package is named after K. David Elworthy, co-author of the Bismut–Elworthy–Li integration-by-parts formula:

$$
\partial_x \mathbb{E}[f(X_T) \mid X_0 = x]
= \mathbb{E}\left[ f(X_T) \cdot \frac{1}{T} \int_0^T \sigma^{-1}(X_s)^\top  \partial_x X_s  \mathrm{d}W_s \right].
$$

Given a symbolic SDE, elworthy differentiates the coefficients symbolically and synthesises the Malliavin weight for the requested Greek. It then lowers the inner-loop body (state update, weight accumulation and payoff) to one Cranelift kernel. Each SIMD lane runs one Monte Carlo path.

<details>
<summary>Packages, documentation and build status</summary>

[![CI](https://github.com/alejandro-soto-franco/elworthy/actions/workflows/ci.yml/badge.svg)](https://github.com/alejandro-soto-franco/elworthy/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/elworthy.svg)](https://crates.io/crates/elworthy)
[![PyPI](https://img.shields.io/pypi/v/elworthy.svg)](https://pypi.org/project/elworthy/)
[![docs.rs](https://docs.rs/elworthy/badge.svg)](https://docs.rs/elworthy)
[![license](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

</details>

## Comparison with Numba

Numba `@njit` accelerates general Python loops. The table lists where elworthy differs.

| Property | Numba pathwise | elworthy BEL |
|---|---|---|
| Smooth payoff delta (call) | correct, fast | correct, similar speed |
| Terminal digital delta | returns 0 (Dirac in `f'`) | terminal digital examples checked against an analytic value; discretised BEL has bias |
| Weight derivation | user writes the integrator | symbolic synthesis from the SDE |
| Output type | Numba arrays | plain NumPy, so arrays can be used in Torch and JAX (this alone does not differentiate simulated weights) |

`python python/benchmarks/demo_digital_payoff_correctness.py` prints a Numba pathwise digital delta of `0.000` (bias `-0.0197`) and an elworthy BEL delta of `0.0198` (bias `+0.0001`) against the analytic `0.0197`.

## Status

Version 0.1 contains:

- A scalar Cranelift JIT with `exp`, `log`, `sin`, `cos` and `sqrt` through libm.
- A two-lane SIMD `VectorKernel` (Cranelift F64X2), including unaligned f64 slices. F64X4 is planned; the existing feature is not a functioning implementation.
- An in-memory structural-hash kernel cache and a disk-persisted AST cache at `$XDG_CACHE_HOME/elworthy/`.
- Euler–Maruyama and Milstein discretisations for scalar SDEs. A multi-dimensional Euler driver clamps CIR and variance components by full truncation.
- Greek drivers:
  - Constant-flow BEL delta (GBM, ABM).
  - General tangent-flow BEL delta (any scalar SDE).
  - Multi-dimensional pathwise delta (Heston and similar models).
  - Rho, vega and arbitrary parameter Greeks by the pathwise estimator (smooth payoffs, any scalar SDE).
  - Rho and vega for exact terminal GBM via the likelihood-ratio score, for terminal payoffs independent of the selected parameter under the relevant integrability conditions. Path-dependent barriers are outside this interface.

## Layout

```
elworthy/
├── elworthy-expr/      symbolic AST, canonicalisation, CSE
├── elworthy-diff/      symbolic differentiation
├── elworthy-weight/    Bismut–Elworthy–Li weight synthesis
├── elworthy-codegen/   Expr to Cranelift IR lowering, scalar interpreter
├── elworthy-rt/        kernel cache, SIMD RNG, Monte Carlo drivers
└── elworthy/           CLI
```

Each subcrate has its own README.

## Performance

Measured on a development laptop (x86_64, one core, release profile):

| Scenario | throughput (M path-steps/s) | speedup vs interpreter |
|---|---:|---:|
| GBM price, tree-walking interpreter | 6.8 | 1.0x |
| GBM price, scalar Cranelift JIT | 150 | 22x |
| GBM price, 2-lane SIMD JIT | 187 | 27x |
| GBM price and BEL delta | 152 | 22x |
| Heston price (2-D) | 55 | 8x |
| Heston price and pathwise delta (2-D, full Jacobian) | 16 | 2.3x |

A kernel cache hit takes 64 ns against about 100 us for a cold Cranelift compile.

The JIT and BEL stack is checked against the Black–Scholes closed form (inline, `libm::erf`) and the [`blackscholes`](https://github.com/hayden4r4/blackscholes-rust) crate (v0.24). The test uses a European call with `S_0 = K = 100`, `r = 0.05`, `sigma = 0.2`, `T = 1`, and 200 000 Milstein paths of 512 steps. Monte Carlo price and BEL delta agree with both references within four standard errors. [BENCHMARK.md](BENCHMARK.md#cross-validation) has the table.

Reproduce with:

```bash
cargo test --release -p elworthy-rt --test benchmark -- --nocapture --ignored
```

[BENCHMARK.md](BENCHMARK.md) lists the methodology and caveats.

## Install

```bash
cargo add elworthy-rt elworthy-expr
```

The CLI installs with:

```bash
cargo install elworthy
```

## Command-line use

```bash
elworthy gbm       --backend jit --paths 10000
elworthy gbm-delta --paths 40000
```

Output of `gbm-delta` at the default parameters:

```
price   ~ 105.12xx (stderr 0.14xx) | closed form 105.1271
delta   ~   1.05xx (stderr 0.02xx) | closed form 1.0513   [Bismut-Elworthy-Li]
```

### SELinux (Fedora and RHEL)

The JIT backend needs the `execmem` permission to map generated code as executable. Under SELinux `enforcing` the kernel denies this to user binaries and the program exits with

```
Error: cranelift module error: Backend error: unable to make memory readable+executable
```

Three workarounds:

- Run through `cargo test`, whose test domain grants `execmem`.
- Relax the policy with `sudo setsebool -P selinuxuser_execheap 1`.
- Pass `--backend interp` to skip the JIT.

Ubuntu, Debian, macOS and most CI runners do not restrict this.

## Planned work

- `VectorKernel4` (AVX2 F64X4) behind the `simd_avx2` feature.
- A general-SDE Malliavin parameter weight that needs no closed-form transition density.
- Gamma by second-order Bismut–Elworthy–Li.
- QuantLib reference benchmarks for Heston delta.

## Licence

Apache License 2.0. See [LICENSE](LICENSE).
