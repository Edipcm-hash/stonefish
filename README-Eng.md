# 🐟 StonefishAI

[![CI](https://github.com/Edipcm-hash/stonefish/actions/workflows/ci.yml/badge.svg)](https://github.com/Edipcm-hash/stonefish/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Dependencies: 0](https://img.shields.io/badge/dependencies-0-brightgreen.svg)

**A from-scratch autograd engine and language-model stack in Rust — ZERO dependencies.**

**222 M parameters · 2.05 billion tokens · 80 tests · 0 dependencies** — on one
RTX 5070, with no ML library underneath.

> **What this is:** autograd, tokenizer, transformer and CUDA kernels, all written by
> hand, training and running on one consumer GPU with an empty `[dependencies]`.
>
> **What this is not:** a chat assistant. The model continues English text; it does
> not answer questions, and it states invented facts with confidence.

```console
$ cargo tree
stonefish_ai v1.0.0
```

Everything from `Tensor` and the topological backward pass to the optimisers and the
CUDA kernels is written in this repository. The CUDA driver, cuBLAS and NVRTC are
loaded at runtime through `LoadLibraryW` / `dlopen` — not even `cudarc`, only the
operating system's library loader. Without CUDA, `--no-default-features` runs
everything on the CPU.

> Turkish: [README-Tr.md](README-Tr.md) · Weights: [StonefishAI/stonefish-222m](https://huggingface.co/StonefishAI/stonefish-222m)
> · Model card: [docs/MODEL-CARD.md](docs/MODEL-CARD.md) · Reproduce: [docs/REPRODUCING.md](docs/REPRODUCING.md)

## v2.0 — what changed

| Measured on the RTX 5070 | v1.0 | v2.0 | Change |
|---|---|---|---|
| 222 M training step (batch 4 × accum 16, ctx 512) | 3.10 s · 10,561 tok/s | **1.94 s · 16,896 tok/s** | **1.6×** |
| 90-second demo (1.78 M model) | 392,051 tok/s | **507,211 tok/s** | 1.29× |
| Generation, 400 tokens | ~142 tok/s | **194 tok/s** | 1.37× |
| Generation, 900 tokens (past the 512 context) | ~0.4 tok/s | **43.8 tok/s** | **~100×** |
| Validation BPC, 8 batches (documented command) | 0.6064 | 0.6064 | unchanged |
| Validation BPC, full 2.05 M-token set | 0.6972 | 0.6972 | unchanged (same weights) |
| Tests | 75 | **80** | +5 |
| `demo` on a machine without the CUDA toolkit | panic | **CPU fallback** | fixed |

The BPC rows are unchanged on purpose: v2.0 fixes *how the code trains and runs*,
not the released weights. Numbers and commands: [docs/v2/BENCH.md](docs/v2/BENCH.md).

A review of the released tree found three training bugs and several crash paths.
All are fixed, with regression tests (details: [REVIEW](docs/v2/REVIEW.md),
[measurements](docs/v2/BENCH.md), [claim verification](docs/v2/EVAL.md)):

- **Gradient accumulation was a no-op** — every parameter-gradient GEMM used
  `beta = 0`, so 15 of the 16 micro-batches in `en-train` were thrown away. The
  published weights were therefore trained on ~128 M gradient tokens, not 2.05 B.
  Fixed (`dev_gemm_acc`) and pinned by `tests/accum.rs`. **The released weights
  predate this fix; a new run must re-tune the learning rate** — the update is now
  16× larger per step.
- **Attention dropout backward was wrong** (mask applied after the GEMM and `dWo`
  computed from the unmasked gradient), i.e. wrong gradients for the default
  `dropout_p = 0.1`. Fixed to match the FFN branch.
- **Checkpoints dropped the Adam moments** while restoring `adam_t`, so a resume
  took a ~3× learning-rate step. SFEN v2 stores `m`/`v` and the dropout seed; v1
  files load with a reset step counter.
- **No more CUDA panics**: availability is probed at runtime (driver + cuBLAS +
  NVRTC) and the CPU path is used when it is missing; `default_state()` makes the
  documented `en-gen`/`en-eval` commands work with the released `*.final.state`.
- **TF32 tensor cores** via `cublasGemmEx` (`CUBLAS_COMPUTE_32F_FAST_TF32`):
  222 M training step **3.10 s → 1.94 s (1.6×)**, 10.5 k → 16.9 k tok/s;
  90-second demo 392 k → 507 k tok/s. `SFISH_TF32=0` restores exact f32.
- **Long generations are ~100× faster**: the KV-cache window slides by an eighth
  and replays once, instead of reprocessing all 512 tokens for every token after
  the context fills (900 tokens: ~0.4 tok/s → 43.6 tok/s).
- `bench` validates its flags, an empty validation split is an error instead of a
  fake "val CE = 0.0000", and `save_gpt` is atomic like the README promised.

## At a glance

| | |
|---|---|
| English GPT (v2, released) | **222,331,904** parameters · 2.05 B tokens · BPC **0.6064** (8-batch) / **0.6972** (full validation) |
| MNIST MLP | **98.14 %** test accuracy |
| Throughput | **10,772 tok/s** at 222 M (v1.0) · **16,900 tok/s** with TF32 (v2.0) |
| GPU-native trainer | **244,698 tok/s** on the 842 K model (28.6× per step) |
| Tests | **80** — 32 gradient · 16 kernel · 4 equivalence/accumulation · 2 KV-cache · 5 checkpoint · 21 unit |
| Dependencies | **none** — `cargo tree` is one line |

## 1. What it can / cannot do

**It can** (all measured):

- **Classify digits** — 98.14 % on MNIST (`train 20 0.5`).
- **Write English** — 222.3 M parameters, exactly one epoch = 2.05 B tokens.
- **Measure itself** — BPC 0.6064 on the first 8 validation batches (32 k tokens,
  the documented command); **0.6972 over the full 2.05 M-token validation set**.
  The headline number is a small, easy slice — see [docs/v2/EVAL.md](docs/v2/EVAL.md).
- **Generate with a KV cache** — 512-token context, temperature/top-k, O(n) generation.
- **Train on the GPU** — device-resident, 10,772 tok/s (16,900 with TF32).
- **Resume** — config and vocabulary inside the checkpoint, atomic writes.

**It cannot:**

- follow instructions, answer questions, translate, summarise or write code — it is not an assistant;
- know facts: "What is the capital of France?" gets prose, not an answer, and the prose is confidently invented;
- reason: no arithmetic, no logical chains, no multi-step inference;
- compete with modern models: 222 M parameters on 2.05 B tokens is 9.2 tokens per parameter, less than half of what scaling studies recommend;
- speak Turkish: the v0.5 Turkish model was a character-level toy and is not part of this release;
- exceed 512 tokens of context;
- run fast on a CPU: about 3 tok/s (the GPU path reaches 160-185 tok/s);
- beat PyTorch meaningfully: 2.6 % ahead at 222 M and 1.3 GB worse on memory.

## 2. Quick start

```bash
cargo build --release                        # --no-default-features on a machine without CUDA
./target/release/stonefish_ai help

# 90-second demo: train from scratch and generate, no downloads
./target/release/stonefish_ai demo 90

# MNIST MLP -> 98.14 %
./target/release/stonefish_ai train 20 0.5
./target/release/stonefish_ai eval

# English GPT (BPE-16k, 222 M)
./target/release/stonefish_ai en-prepare              # learn BPE, build the u16 cache
./target/release/stonefish_ai en-train 2047457313     # ~54 h on one GPU
./target/release/stonefish_ai en-eval 8 data/en/tiny  # loss / perplexity / BPC (8 batches)
./target/release/stonefish_ai en-eval 500 data/en/tiny # the full 2.05 M-token validation set
./target/release/stonefish_ai en-gen "Once upon a time" 150 0.8   # uses stonefish_en.final.state

# Turkish character model (v0.5, historical)
./target/release/stonefish_ai gpt-train 6 8
./target/release/stonefish_ai gpt-gen "Aksham erken iner" 300 0.8

# measurement
./target/release/stonefish_ai test-gpt-profile
./target/release/stonefish_ai test-matmul-bench
```

The data is not committed (`.gitignore`):

| File | Contents | Source |
|---|---|---|
| `data/en/train.txt` | TinyStories v2 + Gutenberg, ~4.1 GB | commands below |
| `data/en/valid.txt` | TinyStories valid, ~18 MB | TinyStories |
| `data/turkish.txt` | Turkish corpus | your own text |
| `data/*-idx*-ubyte` | MNIST | yann.lecun.com |

```powershell
$b = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main"
Invoke-WebRequest "$b/TinyStoriesV2-GPT4-train.txt" -OutFile data/en/train.txt
Invoke-WebRequest "$b/TinyStories-valid.txt"        -OutFile data/en/valid.txt

huggingface-cli download sedthh/gutenberg_english --repo-type dataset --local-dir data/gb
python tools/parquet_to_text.py
Get-Content data/gb/books.txt | Add-Content data/en/train.txt
```

The released model saw **both corpora together** (one epoch = 2.05 B tokens);
TinyStories alone gives a smaller model with a higher validation loss. Every claim in
this file can be reproduced — [docs/REPRODUCING.md](docs/REPRODUCING.md).

## 3. Measured results

Machine: **RTX 5070 (12 GB), 32 GB DDR5, MSI Trident AS**, Windows. Every number was
taken on an idle card, fp32, TF32 off; sharing the GPU with another process corrupts
the measurement.

| Model | Step time | Throughput |
|---|---|---|
| 842 K (GPU-native) | 4.2 ms | **244,698 tok/s** |
| 842 K (CPU + cuBLAS) | 120.8 ms | 8,476 tok/s |
| **222 M, v2 (GPU-native)** | **3.04 s** | **10,772 tok/s** |

English v2 on the held-out set (32,768 tokens):

| Metric | Value | Random baseline |
|---|---|---|
| val loss | **2.0227** nat/token | 9.7041 |
| perplexity | **7.56** | 16,384 |
| BPC | **0.6064** bits/character | 2.909 |

Out of distribution (this README's text, 20,514 tokens): loss **4.5849**, BPC
**3.2914** (its own baseline 6.966). Validation loss is lower than training loss for
two reasons: ~77 % of the mix is Gutenberg while validation is TinyStories only, and
dropout is off at evaluation time.

Against PyTorch, same GPU, same architecture, same batch:

| Implementation | tok/s | ms/step | VRAM |
|---|---|---|---|
| **StonefishAI** | **10,772** | 3,042 | 8.40 GB |
| PyTorch (`scaled_dot_product_attention`) | 10,502 | 3,120 | 7.10 GB |
| PyTorch (naive attention) | 9,996 | 3,278 | 7.60 GB |

At 222 M the gap is 2.6 % and memory is 1.3 GB worse: both sides are bound by the
same GEMMs. At 35.7 M the same comparison was **1.79×** (20,487 vs 10,810 tok/s).

![StonefishAI vs PyTorch](docs/comparison.png)

## 4. Architecture

![One forward pass](docs/architecture.png)

| File | Lines | Responsibility |
|---|---|---|
| [src/tensor.rs](src/tensor.rs) | 182 | 2D matrix, `Rc<RefCell>` tensor, xorshift RNG |
| [src/autograd.rs](src/autograd.rs) | 1106 | 19 ops, topological `backward()`, fused attention |
| [src/transformer.rs](src/transformer.rs) | 290 | RMSNorm, SwiGLU, RoPE, GPT (CPU reference) |
| [src/gpu_train.rs](src/gpu_train.rs) | 1467 | device-resident trainer, hand-written forward/backward |
| [src/bpe.rs](src/bpe.rs) | 313 | byte-level BPE, 16,128 merges |
| [src/corpus.rs](src/corpus.rs) | 306 | u16 disk cache, streaming window reader |
| [src/checkpoint.rs](src/checkpoint.rs) | 400 | checkpoint format, atomic writes |
| [src/main.rs](src/main.rs) | 1739 | CLI with 27 modes, training loops, smoke tests |
| src/sys/ (6 files) | 1415 | CUDA driver, cuBLAS and NVRTC through our own FFI |
| [kernels/stonefish.cu](kernels/stonefish.cu) | 711 | 33 CUDA kernels |

**10,349 lines of Rust** in `src/`, plus 2,322 lines of tests and 711 lines of CUDA.

Design decisions, one line each:

- **Row packing, no `Tensor3D`** — `(B,S,D)` is stored as `(B·S,D)`; everything except attention is already row-wise, so one `backward()` covers a real batch.
- **Fused causal attention** — splitting, scaling, masking, softmax and their backward are one node; they cannot be mis-composed outside it.
- **Row-major GEMM via cuBLAS** — column-major expressed through `transa`/`transb`, so transposes are never materialised.
- **NVRTC, not nvcc** — this machine has no host C++ compiler; device code compiles at runtime (~100-300 ms once) and the PTX is cached under `target/gpu-cache/`.
- **Two trainers, one interface** — CPU autograd is the reference (8,476 tok/s), the device-resident path is the fast one (244,698 tok/s); equivalence tests keep them tied.
- **u16 + disk window** — 2 B tokens would need 16 GB of RAM as `usize`; the cache is 2 bytes/token and training reads 4 KB-1 MB windows.
- **BPE-16k over characters** — the same context covers 4.7× more text; incremental pair counting learns 16k merges in 7 s.

Read `tensor.rs`, `autograd.rs`, `transformer.rs`, `gpu_train.rs` and `sys/`, in that
order; `tests/gradcheck.rs` recomputes every op by central difference.

## 5. Tests

**75 tests** with CUDA, **55** without — the other 20 are kernel comparisons and the
device trainer, which need a GPU.

```bash
cargo test --release                        # CUDA path
cargo test --release --no-default-features  # CPU path
```

32 gradient checks (every op, analytic against numerical), 33 kernels and the device
GEMM modes against the CPU reference, the GPU trainer against CPU autograd (every
gradient plus 5 Adam steps), the KV cache against the full forward pass (5e-8), five
checkpoint corruption cases, and 18 unit tests.

## 6. Known limitations

- **KV cache resets when the window fills** — generation is O(n) until 512 tokens, then O(n·512) per token.
- **512-token context** — longer text needs window sliding; the model never saw more.
- **fp32 only** — no bf16, which is what caps the model at ~250 M on 12 GB.
- **No gradient checkpointing** — activations are kept, so a bigger model does not fit.
- **9.2 tokens per parameter** — half of the ~20 usually recommended; a budget decision.
- **Single GPU, single-threaded CPU path** — no data-parallel or `rayon` path.
- **No SFT/DPO** — the model continues text, it does not behave like an assistant.
- **English only** — the Turkish model is not part of this release.
- **Synchronous checkpoint writes** — 848 MB pauses the run for 1-2 s every 500 steps.
- **Single-sequence generation** — no batching, no speculative decoding.

## 7. Roadmap

v1.0 is done: BPC 0.6064, PyTorch parity 1.8e-05, KV cache matching the forward pass
to 5e-8. v1.5 is engineering of the same model, not a new architecture.

| # | Work | Why | Effort |
|---|---|---|---|
| A1 | **bf16 mixed precision** | 2× speed or 2× model in the same 12 GB; no loss scaling needed | 1-2 weeks |
| A2 | Close the VRAM gap | 8.40 GB against PyTorch's 7.10: chunked cross-entropy, buffer reuse | 3-5 days |
| A3 | Ring-buffer KV cache | constant memory past 512 tokens | 2-3 days |
| A4 | Gradient checkpointing | room for a **400 M model**, 20-30 % slower | ~1 week |
| B1 | Checkpoint v3, one file | config + vocabulary + merges + weights in one `.sfa` | 2-3 days |
| B2 | Sampling: repetition penalty, top-p | the cheapest win in perceived quality | 1 day |
| C1 | A held-out Gutenberg split | 77 % of the mix is Gutenberg, validation is TinyStories only | 2 days |

Targets: **≥ 20,000 tok/s**, **≤ 7.5 GB**, a **400 M** model, one checkpoint file,
and **79** tests. v1.5 keeps the single-GPU, from-scratch premise; SFT/DPO,
multi-GPU, fine-tuning a base model and copying FlashAttention are deliberately out
of scope. On one 12 GB card in fp32 the ceiling is ~250-300 M parameters and ~4 B
tokens, so the endpoint is an honest language model, not an assistant.

## 8. Directory layout

```
StonefishAI/
├── Cargo.toml            # version 1.0.0, empty [dependencies], cuda feature (default)
├── LICENSE               # MIT
├── CHANGELOG.md          # release notes
├── README-Tr.md          # Turkish
├── README-Eng.md         # this file
├── README.md             # language picker
├── kernels/
│   └── stonefish.cu      # 711 lines, 33 CUDA kernels (compiled by NVRTC)
├── src/                  # 28 files, 10,349 lines
│   ├── autograd.rs       # 19 ops, topological backward()
│   ├── sys/              # our own CUDA FFI (1,415 lines)
│   ├── gpu_train.rs      # GPU-native trainer
│   ├── en_train.rs       # English LM training and evaluation
│   ├── bpe.rs            # byte-level BPE-16k
│   └── ...               # tensor, transformer, trainer, checkpoint, corpus
├── tests/                # 6 files, 75 tests (2,322 lines)
├── examples/             # bpe_bench.rs, grad_probe.rs
├── tools/                # 15 Python tools: measurement, charts, guards, release gate
├── docs/                 # MODEL-CARD, REPRODUCING, RELEASE, SAMPLES,
│                         #   HF card, report.json, 7 charts
├── .github/workflows/    # CI: 5 jobs (CPU, CUDA, zero deps, docs, language)
├── data/                 # (not in git) MNIST + corpora
└── runs/                 # (not in git) training manifests
```

`src/sys/` is our own CUDA FFI: driver, cuBLAS and NVRTC are loaded at runtime
through `LoadLibraryW`/`dlopen`. The test count depends on the feature set: 75 with
CUDA, 55 without.

## 9. How zero dependencies works

`[dependencies]` is empty; GPU access is our own FFI layer:

```
src/sys/mod.rs    LoadLibraryW (Windows) / dlopen (Linux) + GetProcAddress,
                  function pointers resolved lazily (OnceLock)
src/sys/cuda.rs   cuInit, cuCtxCreate, cuMemAlloc/HtoD/DtoH/Memset,
                  cuModuleLoadData, cuModuleGetFunction, cuLaunchKernel
src/sys/cublas.rs cublasCreate, cublasSetStream, cublasSgemm,
                  cublasSgemmStridedBatched
src/sys/nvrtc.rs  nvrtcCreateProgram, nvrtcCompileProgram, nvrtcGetPTX
```

- **No CUDA SDK at build time** — no import library, no `build.rs`.
- **Graceful degradation** — if `LoadLibraryW` returns `None`, everything runs on the CPU.
- **Auditable** — 1,415 lines of FFI instead of a crate's abstractions over the same API.
- **Verified** — `test-ffi` checks alloc, copy, PTX load, kernel launch and cuBLAS SGEMM against CPU references (diff **0.0**).

Kernel arguments go into `u64` slots that `cuLaunchKernel` receives by address: no
allocation, no copy.

## 10. How it was built

Five months by hand (XOR → softmax → MNIST → tokenizer → attention → GPT → CUDA),
then three days of audit and hardening: **0 → 75 tests**, the 46.6× wall-clock
speed-up, the move from `cudarc` to our own FFI (`cargo tree` a single line), the v2
architecture, and a 2-billion-token run on one card. The audit found **23 problems**
— 19 code defects and 4 process issues — and every one is now locked down by a test,
a profile or a measurement; that rule is what the guards in CI enforce.

| | 15 June (v0.6) | Today |
|---|---|---|
| Tests | 0 | **75** |
| Dependencies | 4 crates | **0** |
| Largest model | 842 K parameters | **222 M** |
| Data | 2.87 M characters | **2.05 B tokens** |
| Released model | — | **222 M · BPC 0.6064** |

## 11. Licence and citation

**MIT** for code and weights. The training data is not redistributed and keeps its
own licences: TinyStories (CDLA-Sharing-1.0) and Project Gutenberg (public domain in
the US) — that is why `data/` is ignored.

```bibtex
@software{stonefishai2026,
  title  = {StonefishAI: a language model from scratch in Rust with zero dependencies},
  author = {Edipcm-hash},
  year   = {2026},
  url    = {https://github.com/Edipcm-hash/stonefish}
}
```
