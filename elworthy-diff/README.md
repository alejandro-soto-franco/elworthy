# elworthy-diff

[![crates.io](https://img.shields.io/crates/v/elworthy-diff.svg)](https://crates.io/crates/elworthy-diff)
[![docs.rs](https://docs.rs/elworthy-diff/badge.svg)](https://docs.rs/elworthy-diff)

Symbolic differentiation over `elworthy_expr::Expr`.

Part of the [elworthy](https://github.com/alejandro-soto-franco/elworthy) workspace, a Rust JIT compiler for Bismut-Elworthy-Li Monte Carlo Greeks.

## Contents

`diff(expr, wrt)` returns the partial derivative of an expression with respect to any `Var`. It covers constants, variables, sums, products, integer powers and every `Fun` (`exp`, `log`, `sin`, `cos`, `sqrt`).

The result is an unsimplified `Expr` tree. Downstream stages call `elworthy_expr::simplify` for constant folding and identity reduction before lowering. Higher derivatives compose:

```rust
let ddf = diff(&diff(&f, &Var::State(0)), &Var::State(0));
```

## Tests

Unit tests differentiate the SDE coefficients of geometric Brownian motion, Heston and CIR. Property tests in `elworthy-codegen` compare the symbolic derivative with a finite-difference evaluation of the original expression.

## Licence

Apache-2.0.
