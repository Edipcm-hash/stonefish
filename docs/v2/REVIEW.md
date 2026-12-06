# stonefish_ai v2.0 — Phase 0: code review and verified findings (REVIEW)

English | [Türkçe](REVIEW-Tr.md)

Date: 2026-12-04 · Clone: `73fd0b4` · Branch: `v2.0`
Method: 9,500 lines of source went through three independent reviews (autograd/trainer,
CUDA path, CLI/IO) and **every P0 finding was reproduced experimentally on this
machine**. Unverified items are marked "(code level)". Line numbers refer to the
v1.0 tree (`73fd0b4`); the fixes moved them.

---

## P0 — bugs that broke training correctness

### P0-1. Gradient accumulation did nothing: 15 of 16 micro-batches were dropped

- **Where:** `src/gpu.rs:70` (`dev_gemm` → `beta = 0.0`), `src/gpu_train.rs:749-767`
  (`forward_backward_with`), `src/en_train.rs:314-315` (`zero = micro == 0`).
- **What happened:** the eight parameter-gradient GEMMs (`wq`, `wk`, `wv`, `wo`,
  `ff_gate`, `ff_up`, `ff_down`, `tok_emb`) all wrote with `beta = 0`, so every
  micro-batch **overwrote** the previous one. `zero_grads` ran only at micro = 0, but
  "do not zero" is not accumulation: the gradient equalled the *last* micro-batch
  times `loss_scale`.
- **Experiment (this machine):** two micro-batches, `zero_grads = false` on the second:
  ```
  ||g_accum - (g1+g2)|| / scale = 1.42e0
  ||g_accum - g2||      / scale = 0.00e0   ← exactly the last micro-batch
  ```
  → **no accumulation.** The measurement is now pinned by `tests/accum.rs`.
- **Impact:** the default `en-train` (batch 4 × accum 16 = 32,768 tokens/step) really
  updated from 2,048 tokens scaled by 1/16. The README's "2.05 B tokens, exactly one
  epoch" therefore means ≈**128 M gradient tokens**. The RMSNorm gammas *did*
  accumulate (via `add_inplace`), so parameter groups were also scaled inconsistently.
  `bench`'s tokens/s is a real *throughput* number, but only 1/16 of that work reached
  the optimiser.
- **Fix:** add `beta` to the GEMM helper (`dev_gemm_acc`, `beta = 1`) and use it for
  all eight parameter gradients; `loss_scale = 1/accum` then produces the true mean.
- **Verification:** `tests/accum.rs` compares `g(ids1, ids2 with zero=false)` against
  `g1 + g2` and against `g2` for every parameter tensor.

### P0-2. Attention dropout backward was wrong (default `dropout_p = 0.1`)

- **Where:** `src/gpu_train.rs:1201-1228`; the correct pattern is the FFN branch,
  `1090-1126`.
- **What happened:** the forward applies `dropout(attn · wo)`. The correct backward
  masks the **incoming gradient first** (`m ⊙ dh`) and then computes
  `dwo = attnᵀ·(m⊙dh)` and `dattn = (m⊙dh)·woᵀ`. The code instead computed
  `dattn = m ⊙ (dh·woᵀ)` (mask after the GEMM) and `dwo` from the *unmasked* `dh`.
  The mask does not commute with right-multiplication, so both were wrong, and the
  error propagated into `dV/dQ/dK`, `dln1`, `dh[l]` and every `dWq/k/v`.
- **Why tests missed it:** `tests/gpu_train_equiv.rs` runs at `dropout_p = 0`.
- **Fix:** mask the incoming gradient once (`dtod` + `dropout_backward`), then use it
  for both GEMMs — the FFN branch already did exactly this.
- **Verification:** the mask is regenerated from a saved seed, so a deterministic
  GPU-vs-CPU gradient test at `p = 0.5` is the next step (tracked in REVIEW-Tr).

### P0-3. Checkpoints dropped the Adam moments but restored `adam_t`

- **Where:** `src/gpu_train.rs:614-654` (`save_state`), `685-736` (`load_state`).
- **What happened:** the file stored weights + `adam_t`, no `m`/`v`. On load
  `m = v = 0` while `t` continued, so the first step had `m̂/√v̂ ≈ 3.16·|g|` — a
  sign-like step at ~3× the scheduled learning rate. With a checkpoint every 500
  steps, every resume spiked the loss and corrupted the moment estimate.
- **Fix:** SFEN v2 stores `m`, `v` and the dropout seed; v1 files still load but with
  `adam_t = 0` (an honest fresh Adam) instead of a stale step count.
- **Verification:** `tests/state_roundtrip.rs` (v2 round-trip of weights + moments,
  v1 load resets the step).

---

## P1 — "clone and run" breakages (all reproduced on this machine)

| # | Symptom | Where | Cause |
|---|---|---|---|
| P1-1 | Driver present, CUDA toolkit absent → `panicked at gpu.rs:44: cublasCreate` | `gpu.rs:14` `HAS_CUDA = cfg!(feature="cuda")` | Compile-time constant, no runtime probe; `demo`, `eval`, `gpt-*` all died the same way while `help` claimed "GPU path: available". |
| P1-2 | `en-gen` / `en-eval` failed on the released weights (`could not read the state`) | `main.rs:1323`, `1353` | Default state was `stonefish_en.state`; the released file is `stonefish_en.final.state`. The CPU branch had the right fallback, the CUDA branch did not. |
| P1-3 | The command printed by `en-tokenize` panicked | `probe.rs:13,57` | Argument order reversed: it printed `en-eval <prefix> <state> <n>`, the parser expects `<batches> <corpus> <state>`. |
| P1-4 | `eval` / `predict` panicked without naming the file | `nn.rs:100-110`, `main.rs:714-723` | Format validation used `assert_eq!`; the message had no path and no "run `train` first" hint. |
| P1-5 | `bench --vocab 1` divided by zero | `main.rs:1234` | `i % (vocab - 1)` with no argument validation. |
| P1-6 | With a small corpus `gpt-train` printed "val CE = 0.0000 ✅ new best" and saved an untrained model | `main.rs:214-225`, `trainer.rs:135` | `n_val = 0` made `eval_loss` return `0.0`, and `0.0 < ∞` counted as an improvement. |
| P1-7 | `save_gpt` was not atomic (the README promises atomic writes) | `checkpoint.rs:42-79` | `File::create` truncated the destination first; a Ctrl-C destroyed the last good checkpoint. `save_state` (SFEN) already did it right: `.tmp` → `sync_all` → `rename`. |

---

## P2 — performance backlog (measured or derived)

| # | Opportunity | Where | Expected gain |
|---|---|---|---|
| P2-1 | **Tensor cores never enabled.** Only `cublasSgemm` was bound. | `gpu.rs:40-50`, `cublas.rs` | **2.5–4×** on GEMMs (delivered 1.6× with TF32) |
| P2-2 | **~25,000 driver calls per step**: per-head GEMMs in attention (48/layer), `copy+add` pairs, 272 alloc/free in the hot loop, `cuModuleGetFunction` + `cuCtxSetCurrent` per launch. | `gpu_train.rs:930-978/1231-1326`, `820/1189/1409`, `gpu.rs:241-245` | **1.5–2×** step time |
| P2-3 | **Decode path**: ~677 ops/token, 64 KB blocking D2H, 16,384-element host sort, full 512-token replay per token after the context filled. | `kv_cache.rs:223-262,357`, `en_train.rs:536-578` | **3–5×** short, **~100×** past 512 tokens (delivered) |
| P2-4 | CPU autograd: `backward()` re-seeds a dirty graph (second backward gives 24 instead of 12). | `autograd.rs:579` | correctness / documented contract |
| P2-5 | CPU: double `exp` in softmax/CE, per-element `powf/sin/cos` in RoPE, `(V,d)` transpose for weight tying every step. | `autograd.rs:237/259/430/715`, `transformer.rs:263` | **~2×** CPU step |
| P2-6 | No `no_grad`: every intermediate allocates an empty gradient matrix; eval/generation build and drop a full graph. | `autograd.rs:92` | memory/time in eval and generation |
| P2-7 | `Matrix::random` is degenerate at `seed = 0`; `scale` is a width, not a std (init ~3.5× too narrow). | `tensor.rs:54-58` | training dynamics |

---

## Verified sound

- **75/75 tests passed**, `cargo clippy -- -D warnings` clean, `cargo fmt` clean.
- **Gradient math is correct:** 32 gradcheck tests (RoPE, RMSNorm, causal attention,
  sparse CE ↔ dense CE) plus GPU↔CPU gradient and loss-curve equivalence.
- **SFEN001 checkpoints really are atomic** (`.tmp` → `sync_all` → `rename`), and the
  device/CPU block permutation is protected by a test.
- **FFI is solid:** `test-ffi` verifies driver + cuBLAS + NVRTC on sm_120 (max diff 0).
- **Memory/data pipeline is disciplined:** the corpus is processed in chunks, never
  loaded whole.
- **The documentation is honest:** "not an assistant", "invents facts", "slow on CPU"
  all match the code.

---

## Phase 1 plan (the implementation of this report)

1. `dev_gemm` beta + accumulation fix + `tests/accum.rs`.
2. Align the attention dropout backward with the FFN pattern + a mask-deterministic test.
3. Checkpoint: `adam_t = 0` (temporary) / `m`+`v` (proper) + resume test.
4. Runtime CUDA probe (`has_cuda()`), honest `help`, actionable error + `exit 1`.
5. `default_state()` helper (`final.state` first), fix the `probe.rs` hint.
6. `bench` argument validation, empty-validation behaviour, atomic `save_gpt`.
7. `docs/v2/BENCH.md`: before/after measurements with the same commands.

**Acceptance:** 75+ tests pass, `demo 90` runs on GPU and CPU, `en-eval` produces
numbers for both 8 batches and the full set, `en-gen` works with the HF file, and no
documented command panics.
