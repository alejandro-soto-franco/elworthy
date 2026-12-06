# elworthy-expr

[![crates.io](https://img.shields.io/crates/v/elworthy-expr.svg)](https://crates.io/crates/elworthy-expr)
[![docs.rs](https://docs.rs/elworthy-expr/badge.svg)](https://docs.rs/elworthy-expr)

Symbolic expression AST for elworthy.

Part of the [elworthy](https://github.com/alejandro-soto-franco/elworthy) workspace, a Rust JIT compiler for Bismut-Elworthy-Li Monte Carlo Greeks.

## Contents

- `Expr` is a tagged tree of arithmetic nodes (`Const`, `Var`, `Add`, `Mul`, `Pow`, `Fun`).
- `Var` is a typed leaf for SDE state, time, model parameters, Brownian increments and the accumulated Malliavin weight.
- `Fun` lists the transcendental functions the code generator supports (`exp`, `log`, `sin`, `cos`, `sqrt`).
- Operator overloads (`+`, `-`, `*`, unary `-`) keep SDE coefficients close to their mathematical form.
- `simplify` performs constant folding and identity-rule reduction.

`Arc<Expr>` shares subtrees, and common-subexpression elimination and differentiation reuse them without cloning. The enum is small, and matrices, vectors and conditionals are built on top of it.

## Example

```rust
use elworthy_expr::{Expr, Fun};

// Heston vol-of-vol term: xi * sqrt(v)
let v = Expr::state(1);
let xi = Expr::param(2);
let term = xi * v.apply(Fun::Sqrt);
assert_eq!(term.to_string(), "(theta2 * sqrt(x1))");
```

## Licence

Apache-2.0.
