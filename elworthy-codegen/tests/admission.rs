use elworthy_codegen::{CodegenError, KernelShape, LengthError, ScalarKernel, VectorKernel};
use elworthy_expr::{Expr, Var};

#[test]
fn reject_shape_offset_overflow_without_allocation() {
    for lanes in [1usize, 2] {
        let bound = i32::MAX as usize / (8 * lanes);
        let s = KernelShape {
            n_state: bound + 1,
            n_params: 0,
            n_dw: 0,
        };
        let expr = Expr::state(bound as u32);
        if lanes == 1 {
            assert!(matches!(
                ScalarKernel::compile(&expr, s),
                Err(CodegenError::LayoutOverflow { .. })
            ));
        } else {
            assert!(matches!(
                VectorKernel::compile(&expr, s),
                Err(CodegenError::LayoutOverflow { .. })
            ));
        }
    }
    let s = KernelShape {
        n_state: 0,
        n_params: 0,
        n_dw: 0,
    };
    assert!(matches!(
        ScalarKernel::compile(&Expr::var(Var::Weight), s),
        Err(CodegenError::UnsupportedVariable(_))
    ));
}
#[test]
fn simd_unaligned_slice_and_short_output() {
    let shape = KernelShape {
        n_state: 1,
        n_params: 0,
        n_dw: 0,
    };
    let v = VectorKernel::compile(&(Expr::state(0) + Expr::c(1.0)), shape).unwrap();
    #[repr(align(16))]
    struct Align([f64; 4]);
    let input = Align([99.0, 4.0, 7.0, 99.0]);
    let mut out = Align([99.0; 4]);
    assert_eq!(input.0[1..].as_ptr() as usize % 16, 8);
    v.try_call(&input.0[1..3], &[], 0.0, &[], &mut out.0[1..3])
        .unwrap();
    assert_eq!(out.0, [99.0, 5.0, 8.0, 99.0]);
    assert!(matches!(
        v.try_call(&input.0[1..3], &[], 0.0, &[], &mut out.0[..1]),
        Err(LengthError::Output { .. })
    ));
}
#[test]
fn huge_and_signed_exponent() {
    let s = KernelShape {
        n_state: 1,
        n_params: 0,
        n_dw: 0,
    };
    for n in [i32::MIN, -1024, -3, 0, 1, 2, 31, i32::MAX] {
        let e = Expr::state(0).pow(n);
        let k = ScalarKernel::compile(&e, s).unwrap();
        let v = VectorKernel::compile(&e, s).unwrap();
        let mut out = [0.0; 2];
        v.call(&[2.0, -1.0], &[], 0.0, &[], &mut out);
        let want = match n {
            i32::MIN | i32::MAX => {
                if n < 0 {
                    0.0
                } else {
                    f64::INFINITY
                }
            }
            -1024 => f64::from_bits(1u64 << 50),
            _ => 2.0f64.powi(n),
        };
        assert_eq!(k.call(&[2.0], &[], 0.0, &[]), want);
        assert_eq!(out[0], want);
        assert_eq!(out[1], (-1.0f64).powi(n));
    }
}
#[test]
fn bounded_tree() {
    let mut expr = Expr::c(1.0);
    for _ in 0..300 {
        expr = expr + Expr::c(1.0);
    }
    assert!(matches!(
        ScalarKernel::compile(
            &expr,
            KernelShape {
                n_state: 0,
                n_params: 0,
                n_dw: 0
            }
        ),
        Err(CodegenError::RuntimeInput(_))
    ));
}
