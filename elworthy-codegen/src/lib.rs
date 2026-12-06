//! Cranelift lowering for elworthy.
//!
//! This crate offers two evaluation paths over `elworthy_expr::Expr`:
//!
//! 1. A portable scalar interpreter (`eval`), the reference oracle for
//!    correctness tests.
//! 2. A Cranelift-compiled `ScalarKernel` that lowers the same expression
//!    to native machine code with signature
//!    `fn(state: *const f64, params: *const f64, time: f64, dw: *const f64) -> f64`.
//!
//! Property tests check that the JIT matches the interpreter within
//! floating-point rounding for every supported construct.

pub mod cache;
pub mod cpu;
pub mod disk_cache;
pub mod hash;
pub mod interp;
pub mod jit;
pub mod serial;
pub mod vec_jit;

pub use cache::KernelCache;
pub use disk_cache::DiskCache;
pub use hash::expr_hash;
pub use interp::eval;
pub use jit::{CodegenError, KernelShape, LengthError, ScalarKernel};
pub use vec_jit::VectorKernel;
