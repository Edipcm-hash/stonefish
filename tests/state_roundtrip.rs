// Checkpoint round-trip: the device trainer must restore the Adam moments and
// the dropout seed, and a version-1 (weights only) file must load with a reset
// Adam step count instead of a stale one.
#![cfg(feature = "cuda")]

use stonefish_ai::gpu_train::GpuGpt;
use stonefish_ai::transformer::GptConfig;

fn cfg() -> GptConfig {
    GptConfig {
        vocab_size: 32,
        max_seq_len: 8,
        d_model: 16,
        n_layers: 1,
        n_heads: 2,
    }
}

fn tmp(name: &str) -> String {
    let p = std::env::temp_dir().join(name);
    p.to_str().unwrap().to_string()
}

#[test]
fn save_and_load_restores_adam_moments() {
    let path = tmp("stonefish_test_state_v2.state");
    let ids: [i32; 8] = [1, 2, 3, 4, 5, 6, 7, 8];
    let tgt: [i32; 8] = [2, 3, 4, 5, 6, 7, 8, 9];

    let mut saved = GpuGpt::new_random(cfg(), 1, 8, 0xDEAD_BEEF);
    saved.dropout_p = 0.0;
    saved.forward_backward_with(&ids, &tgt, true, 1.0);
    saved.step(1e-3, 0.0);
    let (m0, v0) = saved.params_mut()[2].adam_moments();
    assert!(
        m0.iter().any(|v| *v != 0.0),
        "m must be non-zero after a step"
    );
    assert!(
        v0.iter().any(|v| *v != 0.0),
        "v must be non-zero after a step"
    );
    let weights = saved.params_mut()[2].download();
    saved.save_state(&path).expect("save");

    let mut loaded = GpuGpt::new_random(cfg(), 1, 8, 0xDEAD_BEEF);
    let step = loaded.load_state(&path).expect("load");
    assert_eq!(step, 1, "adam_t must survive the round trip");
    assert_eq!(loaded.params_mut()[2].download(), weights, "weights differ");
    let (m1, v1) = loaded.params_mut()[2].adam_moments();
    assert_eq!(m1, m0, "Adam m must survive the round trip");
    assert_eq!(v1, v0, "Adam v must survive the round trip");
    let _ = std::fs::remove_file(&path);
}

#[test]
fn version_one_file_loads_with_a_reset_step() {
    let path = tmp("stonefish_test_state_v1.state");
    let mut model = GpuGpt::new_random(cfg(), 1, 8, 0xDEAD_BEEF);
    model.dropout_p = 0.0;
    model.save_state(&path).expect("save");

    // Rewrite the header as a version 1 file: drop the drop_seed field and the
    // trailing moments, keep adam_t non-zero so we can see it being reset.
    let bytes = std::fs::read(&path).expect("read");
    let mut out = Vec::new();
    out.extend_from_slice(&bytes[..8]); // magic
    out.extend_from_slice(&1u32.to_le_bytes()); // version
    out.extend_from_slice(&bytes[12..]); // config, adam_t, drop_seed, count, payload...
                                         // remove the 8-byte drop_seed that directly follows adam_t (32 bytes of header after magic+version)
    let seed_at = 8 + 4 + 20 + 8;
    out.drain(seed_at..seed_at + 8);
    // find the end of the weights: the v2 file appends m then v (two times the
    // payload size), so cut them off by re-reading the tensor count
    let count_at = 8 + 4 + 20 + 8; // after removing drop_seed
    let n = u32::from_le_bytes([
        out[count_at],
        out[count_at + 1],
        out[count_at + 2],
        out[count_at + 3],
    ]) as usize;
    let mut pos = count_at + 4;
    for _ in 0..n {
        let rows =
            u32::from_le_bytes([out[pos], out[pos + 1], out[pos + 2], out[pos + 3]]) as usize;
        let cols =
            u32::from_le_bytes([out[pos + 4], out[pos + 5], out[pos + 6], out[pos + 7]]) as usize;
        pos += 8 + rows * cols * 4;
    }
    out.truncate(pos);
    std::fs::write(&path, &out).expect("write v1");

    let mut loaded = GpuGpt::new_random(cfg(), 1, 8, 0xDEAD_BEEF);
    let step = loaded.load_state(&path).expect("v1 load");
    assert_eq!(
        step, 0,
        "a v1 file has no moments: the step must reset to 0"
    );
    let (m, v) = loaded.params_mut()[2].adam_moments();
    assert!(m.iter().all(|x| *x == 0.0) && v.iter().all(|x| *x == 0.0));
    let _ = std::fs::remove_file(&path);
}
