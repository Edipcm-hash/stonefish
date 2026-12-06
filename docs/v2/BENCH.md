# stonefish_ai v2.0 — measurement report (BENCH)

English | [Türkçe](BENCH-Tr.md)

Date: 2026-12-04 · RTX 5070 12 GB · CUDA 13.5 · Windows 11 25H2 · Rust 1.100
Every number below came from the same command, on the same machine, with `--release`.

## 1. Training step — 222 M model (batch 4 × accum 16, ctx 512 = 32,768 tokens/step)

`stonefish_ai bench --steps 20`

| Version | Step time | Throughput | Note |
|---|---|---|---|
| v1.0 (released) | 3.103 s | 10,561 tok/s | reference |
| v2.0, TF32 off | 3.107 s | 10,545 tok/s | the kernel-handle cache alone was not measurable |
| **v2.0, TF32 on** | **1.939–1.972 s** | **16,612–16,896 tok/s** | **1.58–1.60×** |

TF32 is enabled through `cublasGemmEx` + `CUBLAS_COMPUTE_32F_FAST_TF32`, not
`cublasSetMathMode`: the latter is rejected by CUDA 13 (`CUBLAS_STATUS_NOT_SUPPORTED`)
and broke every GEMM on the first attempt, so the Ex path falls back to SGEMM on the
first rejection.

**Numerical parity:** in the same 20-step run the final loss was 6.1107 with TF32 and
6.1148 without (0.07% apart). TF32 is only enabled by the training entry points
(`en-train`, `bench`, `demo`); `en-eval` and the GPU↔CPU equivalence tests stay on
exact f32. `SFISH_TF32=0` disables it.

## 2. Demo — 1.78 M model, 90 seconds

| Version | Measured throughput | Planned steps |
|---|---|---|
| v1.0 | 392,051 tok/s | 17,595 |
| v2.0 (TF32) | **506,994 tok/s** | 24,008 |

On the small model the bottleneck is still kernel launches, so the gain stops at 1.29×.

## 3. Generation (KV-cache)

`en-gen "Once upon a time" <n> 0.8`

| n | v1.0 | v2.0 |
|---|---|---|
| 400 tokens | ~142 tok/s | **194 tok/s** |
| 900 tokens | **~0.4 tok/s** (every token after the context filled reprocessed the whole 512-token window) | **43.6 tok/s** |

When the context fills, the window now slides by an eighth and is replayed **once**;
43.6 tok/s at 900 tokens is ~100× the old behaviour. Top-k sampling also uses
`select_nth_unstable_by` (O(n)) instead of sorting all 16,384 logits.

## 4. Evaluation (unchanged — these numbers verify claims)

`en-eval <batches> data/en/tiny stonefish_en.final.state`

| batches | tokens | loss | ppl | BPC |
|---|---|---|---|---|
| 2 | 8,192 | 1.8025 | 6.07 | 0.5404 |
| 8 | 32,768 | 2.0227 | 7.56 | **0.6064** (the README number) |
| 32 | 131,072 | 2.2707 | 9.69 | 0.6807 |
| 500 | 2,048,000 | 2.3258 | 10.23 | 0.6972 |

The GPU evaluation path matches a pure-CPU reference exactly (2 batches: CPU 1.8025 =
GPU 1.8025; CPU peak RAM 9.8 GB) — so the gap is not the eval path, it is that the
first 32k tokens of the validation set are easy.

## 5. Tests

| | v1.0 | v2.0 |
|---|---|---|
| Test count | 75 | **80** |
| Passing | 75 | **80** |
| clippy `-D warnings` | clean | clean |
| `cargo fmt --check` | clean | clean |

New: `tests/accum.rs` (per-parameter gradient accumulation), `tests/state_roundtrip.rs`
(checkpoint v1/v2, Adam moments), `tests/tf32_gemm.rs` (TF32 ↔ f32 tolerance).

## 6. Hardware limits (for reference)

- 12 GB VRAM: 222 M f32 training peaks at ~8 GB; **500 M fits only with bf16 +
  8-bit Adam**.
- PCIe 5.0 ×16, 672 GB/s theoretical bandwidth; generation is still bandwidth-bound
  (222 M f32 = 889 MB/token → roofline ~756 tok/s, measured 194 tok/s ≈ 26%).
- Under load the GPU sits at 160 W / 66 °C / 2857 MHz — no thermal or power limit.
