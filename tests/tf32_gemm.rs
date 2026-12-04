// TF32 numerics: the tensor-core path must stay within a documented tolerance
// of the f32 GEMM, and switching it off must restore the exact path.
#![cfg(feature = "cuda")]

use stonefish_ai::gpu;
use stonefish_ai::tensor::Matrix;

fn relerr(a: &Matrix, b: &Matrix) -> f32 {
    assert_eq!((a.rows, a.cols), (b.rows, b.cols));
    let mut diff = 0.0f64;
    let mut scale = 0.0f64;
    for (x, y) in a.data.iter().zip(b.data.iter()) {
        diff += ((x - y) as f64).powi(2);
        scale += (*x as f64).powi(2);
    }
    (diff.sqrt() / scale.sqrt().max(1e-12)) as f32
}

fn random(rows: usize, cols: usize, seed: u64) -> Matrix {
    let mut s = seed;
    Matrix::random(rows, cols, 1.0, &mut s)
}

#[test]
fn tf32_is_close_and_can_be_disabled() {
    let a = random(128, 128, 0xDEAD_BEEF);
    let b = random(128, 128, 0x1234_5678);
    let exact = a.matmul(&b);

    gpu::set_tf32(false);
    let f32_gpu = gpu::matmul_gpu(&a, &b);
    let f32_err = relerr(&f32_gpu, &exact);
    assert!(f32_err < 1e-5, "f32 GEMM must match the CPU: {f32_err:.2e}");

    gpu::set_tf32(true);
    let tf32_gpu = gpu::matmul_gpu(&a, &b);
    let tf32_err = relerr(&tf32_gpu, &exact);
    assert!(
        tf32_err < 5e-3,
        "TF32 GEMM must stay within 5e-3 of f32: {tf32_err:.2e}"
    );

    gpu::set_tf32(false);
    let back = gpu::matmul_gpu(&a, &b);
    assert!(
        relerr(&back, &exact) < 1e-5,
        "disabling TF32 must restore f32"
    );
}
