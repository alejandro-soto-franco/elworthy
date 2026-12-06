# elworthy

[![crates.io](https://img.shields.io/crates/v/elworthy.svg)](https://crates.io/crates/elworthy)
[![docs.rs](https://docs.rs/elworthy/badge.svg)](https://docs.rs/elworthy)

Command-line entry point for the elworthy Monte Carlo toolchain.

Part of the [elworthy](https://github.com/alejandro-soto-franco/elworthy) workspace, a Rust JIT compiler for Bismut-Elworthy-Li Monte Carlo Greeks.

## Install

```bash
cargo install elworthy
```

From a workspace checkout:

```bash
cargo install --path elworthy
```

## Commands

### `gbm`

Scalar Euler-Maruyama run on geometric Brownian motion:

```bash
elworthy gbm --backend jit --r 0.05 --sigma 0.2 --x0 100 --t 1.0 --paths 20000
```

`--backend interp` selects the tree-walking interpreter. The interpreter is slower and needs no `execmem` permission.

### `gbm-delta`

Bismut-Elworthy-Li delta on GBM with the constant-flow Malliavin weight:

```bash
elworthy gbm-delta --paths 40000
```

Output at the default parameters:

```
price   ~ 105.12xx (stderr 0.14xx) | closed form 105.1271
delta   ~   1.05xx (stderr 0.02xx) | closed form 1.0513
```

`elworthy-weight` and `elworthy-diff` synthesise the weight symbolically and Cranelift lowers it to a kernel.

## SELinux (Fedora and RHEL)

The JIT backend needs the `execmem` permission to map generated code as executable. Under SELinux `enforcing` the kernel denies it to ordinary user binaries:

```
Error: cranelift module error: Backend error: unable to make memory readable+executable
```

Three workarounds:

- Run through `cargo test`, whose test domain grants `execmem`.
- Relax the policy with `sudo setsebool -P selinuxuser_execheap 1`.
- Pass `--backend interp`.

The workspace [README](../README.md) describes the other commands and the Python API.

## Licence

Apache-2.0.
