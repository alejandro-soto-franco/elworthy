# elworthy-codegen

[![crates.io](https://img.shields.io/crates/v/elworthy-codegen.svg)](https://crates.io/crates/elworthy-codegen)
[![docs.rs](https://docs.rs/elworthy-codegen/badge.svg)](https://docs.rs/elworthy-codegen)

Cranelift lowering of elworthy expression trees and a reference scalar interpreter.

Part of the [elworthy](https://github.com/alejandro-soto-franco/elworthy) workspace, a Rust JIT compiler for Bismut–Elworthy–Li Monte Carlo Greeks.

## Contents

- `eval(expr, env)` is a tree-walking scalar interpreter. The JIT correctness tests use it as the oracle.
- `ScalarKernel` is a Cranelift-compiled scalar function built from any `Expr`:

  ```
  fn(state: *const f64, params: *const f64, time: f64, dw: *const f64) -> f64
  ```

- `VectorKernel` is a two-lane Cranelift SIMD kernel (128-bit `f64x2`) that evaluates two Monte Carlo paths per call. Inputs use a structure-of-arrays layout and `params` and `time` are broadcast. It supports arithmetic, integer powers and `sqrt`. The `Fun` variants `exp`, `log`, `sin` and `cos` run per lane through `extractlane`, a libm call and `insertlane`.
- `KernelCache` is an in-memory structural-hash cache that reuses kernels across calibration loops.
- `DiskCache` persists the canonicalised `Expr` (not machine code) at `$ELWORTHY_CACHE_DIR`, `$XDG_CACHE_HOME/elworthy/` or `~/.cache/elworthy/`. Writes are atomic by rename and a format-version stamp detects stale files.
- `serial` is a compact binary `Expr` serialisation with roundtrip tests.
- `cpu::has_avx2` and `preferred_f64_lanes` detect CPU features at runtime for the feature-gated `simd_avx2` path.

## Lowering

| Node | Cranelift lowering |
|---|---|
| `Const` | `f64const` |
| `Var::State(i)` | load from `state + i * 8` |
| `Var::Param(i)` | load from `params + i * 8` |
| `Var::DW(i)` | load from `dw + i * 8` |
| `Var::Time` | scalar function argument |
| `Add` | `fadd` |
| `Mul` | `fmul` |
| `Pow(n)` | unrolled multiplication, with a reciprocal for negative exponents |
| `Fun::Sqrt` | Cranelift `sqrt` |
| `Fun::Exp`, `Log`, `Sin`, `Cos` | libm call through an imported symbol (scalar), per-lane `extractlane`, libm and `insertlane` (vector) |

## Tests

A `proptest` suite compares every JIT kernel with the scalar interpreter on random inputs. `VectorKernel` lanes are compared with the scalar JIT across 96 random expressions.

## Planned work

- `VectorKernel4` (AVX2 `f64x4`) behind the `simd_avx2` feature.
- An optional LLVM backend through `inkwell` for autovectorisation comparisons.

## Licence

Apache-2.0.
