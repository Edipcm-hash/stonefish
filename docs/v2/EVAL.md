# stonefish_ai v2.0 — Phase 0: verification report (EVAL)

English | [Türkçe](EVAL-Tr.md)

Date: 2026-12-04 · Hardware: RTX 5070 12 GB, Core Ultra 7 265F, 32 GB DDR5-5600, Windows 11 25H2
Environment: CUDA 13.5.37 (`D:\NVIDIA\CUDA\13.5`), Rust 1.100.0, `cargo build --release` (default, `cuda`)
Clone: `main` = `73fd0b4` (identical to GitHub), working branch `v2.0`

## 1. Artifacts used

| File | Source | Size | SHA256 (first 16) |
|---|---|---|---|
| `stonefish_en.final.state` | HF `StonefishAI/stonefish-222m` | 889,328,828 B (848.1 MiB) | `2B545E7166443518` |
| `data/en/tiny.bpe` | HF `StonefishAI/stonefish-222m` | 126.0 KB | `67DFBDD324A2106F` |
| `data/en/tiny.txt` | HF `roneneldan/TinyStories` → `TinyStories-valid.txt` | 18.55 MB | `94E431816C4CCE81` |
| `data/en/tiny.valid.bin` | `stonefish_ai en-tokenize data/en/tiny` | 4,041,031 tokens | — |

## 2. Model identity verified

`en-eval` reads the header from the state file:

```
Model: d=1024, layers=16, heads=8, ctx=512, vocab=16384 (step 62483)
```

That matches the model card exactly: 222,331,904 parameters, 16 layers / 1024 width /
8 heads / 512 context / 16,384 vocabulary. SwiGLU hidden = `swiglu_hidden(1024) = 2816`
(the card says 2816) — the architecture claim is correct.

## 3. README numbers reproduce — but only on 8 batches

`en-eval <batches> data/en/tiny stonefish_en.final.state` (batch = 8 × 512 = 4,096 tokens):

| batches | sampled tokens | val loss | ppl | BPC |
|---|---|---|---|---|
| 2 | 8,192 | 1.8025 | 6.07 | 0.5404 |
| **8** | **32,768** | **2.0227** | **7.56** | **0.6064** |
| 32 | 131,072 | 2.2707 | 9.69 | 0.6807 |
| 128 | 524,288 | 2.3454 | 10.44 | 0.7031 |
| 500 (≈ all) | 2,048,000 | 2.3258 | 10.23 | 0.6972 |

**The 8-batch row is exactly the README claim** (2.0227 / 7.56 / 0.6064), so the number
is not invented — it is reproducible. But:

1. **The full validation set is 2.33 nat/token**, while the 8-batch slice is 2.02 — a
   0.30 nat (15% BPC) gap. The validation set is not shuffled, so the first 32k tokens
   happen to be easier.
2. The command the README itself documents is `en-eval 8 ...`, i.e. the headline number
   comes from 0.8% of the 4.04 M-token set and is **optimistic**.
3. `BPC` depends on chars/token: 4.812 here (18.55 MB / 4.04 M tokens). Any BPC claim
   must state that basis.

**Recommendation (Phase 1):** make `en-eval` default to the full set (or a seeded
random sample) and print "evaluated X of Y tokens (Z%)"; report both numbers in the
README; shuffle the validation windows.

## 4. Throughput claims

| Measurement | README | This machine | Status |
|---|---|---|---|
| Training (222 M, batch 4×accum 16, ctx 512) | 10,772 tok/s | **10,561 tok/s** (`bench`, 3.103 ms/step) | ✅ |
| Evaluation (forward) | — | 20,794 tok/s (batch 8×512) | — |
| Demo (1.78 M model, GPU) | — | 392,051 tok/s training | ✅ consistent |
| Demo (CPU, `--no-default-features`) | "3 tok/s" | 5,324 tok/s (small model) | ✅ different model size |
| FFI self-test | — | sm_120, NVRTC 36 ms, cuBLAS max diff 0 | ✅ |
| Tests | 75 | 75/75 passed | ✅ |
| Clippy | clean | `-D warnings` clean | ✅ |

`bench` measures 32,768 *forward* tokens per step; for the fact that gradients only came
from the last micro-batch see REVIEW P0-1 — "10,561 tok/s" is a real *throughput*
number, but the trained model saw 1/16 of those tokens.

## 5. The HF model-card commands do not run

The model card says: "put `stonefish_en.final.state` and `data/en/tiny.bpe` in place,
then `cargo run --release -- en-gen "Once upon a time" 150 0.8`".

Reality: the CUDA `en-gen` hard-codes the state name `stonefish_en.state`
(`main.rs:1353`). With the released file name:

```
thread 'main' panicked at src\en_train.rs:490:38: could not read the state: Os { code: 2 ... }
```

The same applies to `en-eval`, whose default state is `stonefish_en.state`
(`main.rs:1323`), so the README §2 command `en-eval 8 data/en/tiny` also exited 101.

In addition, the suggestion printed by `en-tokenize` had the arguments reversed
(`probe.rs:57`): it printed `en-eval <prefix> <state> <n>` while the parser expects
`en-eval <batches> <corpus> <state>` (`main.rs:1315-1323`). Following it verbatim gave a
BPE error.

## 6. Conclusion

- The claimed **architecture, weights, tests and throughput** were verified.
- The claimed **BPC/perplexity** reproduces only on the 8-batch slice; the full
  validation set is worse (2.3258 / 10.23 / 0.6972).
- The **`en-gen`/`en-eval` commands** in the model card and the README did not run as
  written.
- Training itself had a serious defect: **gradient accumulation did nothing**
  (REVIEW P0-1), which means the released model was trained on 1/16 of the 2.05 B
  tokens (≈128 M). That is v2.0's biggest opportunity: fixed, the same hardware can
  produce a substantially better model.
