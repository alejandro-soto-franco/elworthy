//! Finite arithmetic/derivative receipt from actual scalar and vector machine code.
use elworthy_codegen::{KernelShape, ScalarKernel, VectorKernel};
use elworthy_diff::diff;
use elworthy_expr::{simplify, Expr, Var};
fn main() {
    let a = Expr::state(0);
    let b = Expr::state(1);
    let e = Expr::c(2.0) * a.clone() * b.clone() + a.clone() + Expr::c(3.0) * b;
    let expressions = [
        e.clone(),
        simplify(&diff(&e, &Var::State(0))),
        simplify(&diff(&e, &Var::State(1))),
    ];
    let shape = KernelShape {
        n_state: 2,
        n_params: 0,
        n_dw: 0,
    };
    let scalar: Vec<_> = expressions
        .iter()
        .map(|e| ScalarKernel::compile(e, shape).unwrap())
        .collect();
    let vector: Vec<_> = expressions
        .iter()
        .map(|e| VectorKernel::compile(e, shape).unwrap())
        .collect();
    println!("a,b,scalar,simd,da_scalar,da_simd,db_scalar,db_simd");
    for i in (0..4096u64).step_by(2) {
        let as_ = [(37 * i + 1) % 65536, (37 * (i + 1) + 1) % 65536];
        let bs_ = [(61 * i + 7) % 65536, (61 * (i + 1) + 7) % 65536];
        let state = [as_[0] as f64, as_[1] as f64, bs_[0] as f64, bs_[1] as f64];
        let mut v = [[0.0; 2]; 3];
        for j in 0..3 {
            vector[j].call(&state, &[], 0.0, &[], &mut v[j]);
        }
        for lane in 0..2 {
            let a = as_[lane];
            let b = bs_[lane];
            let exact = [2 * a * b + a + 3 * b, 2 * b + 1, 2 * a + 3];
            let mut s = [0.0; 3];
            for j in 0..3 {
                s[j] = scalar[j].call(&[a as f64, b as f64], &[], 0.0, &[]);
                assert_eq!(s[j], exact[j] as f64);
                assert_eq!(v[j][lane], s[j]);
            }
            println!(
                "{a},{b},{},{},{},{},{},{}",
                s[0] as u64,
                v[0][lane] as u64,
                s[1] as u64,
                v[1][lane] as u64,
                s[2] as u64,
                v[2][lane] as u64
            );
        }
    }
}
