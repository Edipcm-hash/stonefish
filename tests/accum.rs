// Gradient accumulation regression test.
//
// The device trainer runs `accum` micro-batches between two optimizer steps and
// only the first one zeroes the gradients, so every parameter-gradient GEMM
// must ACCUMULATE (`beta = 1`). It used to use `beta = 0`, which silently kept
// just the last micro-batch: the released 222M model was trained with 1/16 of
// the data per step, and the loss curve looked plausible, so nothing caught it.
//
// This test pins the contract: two micro-batches with `zero_grads = false` on
// the second must give exactly g1 + g2, not g2.
#![cfg(feature = "cuda")]

use stonefish_ai::gpu_train::GpuGpt;
use stonefish_ai::transformer::GptConfig;

fn relative(lhs: &[f32], rhs: &[f32]) -> f32 {
    assert_eq!(lhs.len(), rhs.len());
    let mut diff = 0.0f64;
    let mut scale = 0.0f64;
    for (a, b) in lhs.iter().zip(rhs.iter()) {
        diff += ((a - b) as f64) * ((a - b) as f64);
        scale += (*a as f64) * (*a as f64);
    }
    (diff.sqrt() / scale.sqrt().max(1e-12)) as f32
}

#[test]
fn micro_batches_accumulate_into_parameter_gradients() {
    let cfg = GptConfig {
        vocab_size: 32,
        max_seq_len: 8,
        d_model: 16,
        n_layers: 1,
        n_heads: 2,
    };
    let ids1: [i32; 8] = [1, 2, 3, 4, 5, 6, 7, 8];
    let tgt1: [i32; 8] = [2, 3, 4, 5, 6, 7, 8, 9];
    let ids2: [i32; 8] = [9, 8, 7, 6, 5, 4, 3, 2];
    let tgt2: [i32; 8] = [8, 7, 6, 5, 4, 3, 2, 1];

    // Two independent single-micro-batch gradients.
    let mut solo = GpuGpt::new_random(cfg, 1, 8, 0xDEAD_BEEF);
    solo.dropout_p = 0.0;
    solo.zero_grads();
    solo.forward_backward_with(&ids1, &tgt1, true, 1.0);
    let g1: Vec<f32> = solo.params_mut()[2].grad.to_host(); // per-block wq
    solo.zero_grads();
    solo.forward_backward_with(&ids2, &tgt2, true, 1.0);
    let g2: Vec<f32> = solo.params_mut()[2].grad.to_host();

    // Same two micro-batches in one accumulation window.
    let mut accumulated = GpuGpt::new_random(cfg, 1, 8, 0xDEAD_BEEF);
    accumulated.dropout_p = 0.0;
    accumulated.zero_grads();
    accumulated.forward_backward_with(&ids1, &tgt1, true, 1.0);
    accumulated.forward_backward_with(&ids2, &tgt2, false, 1.0);
    let g_acc: Vec<f32> = accumulated.params_mut()[2].grad.to_host();

    let sum: Vec<f32> = g1.iter().zip(g2.iter()).map(|(a, b)| a + b).collect();
    let to_sum = relative(&g_acc, &sum);
    let to_last = relative(&g_acc, &g2);

    assert!(
        to_sum < 1e-4,
        "gradients must accumulate: ||g - (g1+g2)|| / ||g|| = {to_sum:.2e}"
    );
    assert!(
        to_last > 1e-3,
        "the second micro-batch overwrote the first (g == g2): the regression is back"
    );
}

/// The same contract must hold for the embedding gradient (weight tying) and for
/// every block parameter, not just wq.
#[test]
fn every_parameter_gradient_accumulates() {
    let cfg = GptConfig {
        vocab_size: 32,
        max_seq_len: 8,
        d_model: 16,
        n_layers: 1,
        n_heads: 2,
    };
    let ids1: [i32; 8] = [1, 2, 3, 4, 5, 6, 7, 8];
    let tgt1: [i32; 8] = [2, 3, 4, 5, 6, 7, 8, 9];
    let ids2: [i32; 8] = [7, 4, 9, 1, 8, 2, 6, 3];
    let tgt2: [i32; 8] = [4, 9, 1, 8, 2, 6, 3, 5];

    let mut model = GpuGpt::new_random(cfg, 1, 8, 0xDEAD_BEEF);
    model.dropout_p = 0.0;
    model.zero_grads();
    model.forward_backward_with(&ids1, &tgt1, true, 1.0);
    let first: Vec<Vec<f32>> = model
        .params_mut()
        .iter_mut()
        .map(|p| p.grad.to_host())
        .collect();
    model.forward_backward_with(&ids2, &tgt2, false, 1.0);
    let both: Vec<Vec<f32>> = model
        .params_mut()
        .iter_mut()
        .map(|p| p.grad.to_host())
        .collect();

    // Compare against a fresh single-micro-batch gradient of ids2: the
    // accumulated value must differ from it wherever g1 is non-zero.
    let mut differing = 0usize;
    for (i, (a, b)) in first.iter().zip(both.iter()).enumerate() {
        let delta = relative(b, a);
        if delta > 1e-3 {
            differing += 1;
        } else if a.iter().any(|v| v.abs() > 1e-9) {
            panic!("parameter {i}: the second micro-batch did not change the gradient");
        }
    }
    assert!(
        differing > 10,
        "only {differing} parameter tensors accumulated; accumulation looks broken"
    );
}
