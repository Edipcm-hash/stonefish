# stonefish_ai v2.0 — Faz 0: doğrulama raporu (EVAL)

Turkish | [English](EVAL.md)

Tarih: 2026-12-04 · Donanım: RTX 5070 12 GB, i7 Ultra 265F, 32 GB DDR5-5600, Windows 11 25H2
Ortam: CUDA 13.5.37 (`D:\NVIDIA\CUDA\13.5`), Rust 1.100.0, `cargo build --release` (varsayılan, `cuda`)
Klon: `D:\work\stonefish`, `main` = `73fd0b4` (GitHub ile birebir), çalışma dalı `v2.0`

## 1. Kullanılan artefaktlar

| Dosya | Kaynak | Boyut | SHA256 (ilk 16) |
|---|---|---|---|
| `stonefish_en.final.state` | HF `StonefishAI/stonefish-222m` | 889.328.828 B (848,1 MiB) | `2B545E7166443518` |
| `data/en/tiny.bpe` | HF `StonefishAI/stonefish-222m` | 126,0 KB | `67DFBDD324A2106F` |
| `data/en/tiny.txt` | HF `roneneldan/TinyStories` → `TinyStories-valid.txt` | 18,55 MB | `94E431816C4CCE81` |
| `data/en/tiny.valid.bin` | `stonefish_ai en-tokenize data/en/tiny` | 4.041.031 token | — |

## 2. Model kimliği doğrulandı

`en-eval` başlığı state dosyasından okuyor:

```
Model: d=1024, layers=16, heads=8, ctx=512, vocab=16384 (step 62483)
```

Model kartındaki 222.331.904 parametre, 16 katman / 1024 genişlik / 8 kafa / 512 bağlam /
16.384 sözlük ile birebir uyuşuyor. SwiGLU hidden = `swiglu_hidden(1024) = 2816` (kartta
da 2816) — mimari iddiası doğru.

## 3. README sayıları: birebir tutuyor — ama sadece 8 batch'te

`en-eval <batches> data/en/tiny stonefish_en.final.state` (batch = 8 × 512 = 4.096 token):

| batch | Örneklenen token | val loss | ppl | BPC |
|---|---|---|---|---|
| 2 | 8.192 | 1,8025 | 6,07 | 0,5404 |
| **8** | **32.768** | **2,0227** | **7,56** | **0,6064** |
| 32 | 131.072 | 2,2707 | 9,69 | 0,6807 |
| 128 | 524.288 | 2,3454 | 10,44 | 0,7031 |
| 500 (tümü ≈) | 2.048.000 | 2,3258 | 10,23 | 0,6972 |

**8 batch satırı README'deki iddianın tam kendisi** (2.0227 / 7.56 / 0.6064). Yani sayı
uydurma değil, üretilebilir. Ancak:

1. **Doğrulama setinin tamamı 2.33 nat/token**, 8 batch'lik dilim ise 2.02. Fark 0,30 nat
   (%15 BPC) — doğrulama seti karıştırılmadığı için ilk 32 bin token seçilmiş gibi kolay.
2. README'nin kendi önerdiği komut da `en-eval 8 ...` — yani belgelenen sayı, 4,04 M token'lık
   setin %0,8'lik baş kısmından geliyor ve **iyimser**.
3. `BPC` tanımı `chars/token`'a bağlı: bu sette 4,812 (18,55 MB / 4,04 M token). BPC'yi
   başka bir korpusta raporlarken bu tabanın yazılması şart.

**Öneri (Faz 1):** `en-eval` tüm seti (veya sabit tohumlu rastgele örneklemi) varsayılan
alsın, "evaluated X of Y tokens (Z %)" yazsın; README'de hem 8-batch hem tam-set sayısı
birlikte verilsin. Ayrıca doğrulama seti karıştırılmalı (`fill_pair` rastgele pencere).

## 4. Hız iddiaları

| Ölçüm | README | Bu makinede | Durum |
|---|---|---|---|
| Eğitim (222M, batch 4×accum 16, ctx 512) | 10.772 tok/s | **10.561 tok/s** (`bench`, 3.103 ms/adım) | ✅ |
| Değerlendirme (forward) | — | 20.794 tok/s (batch 8×512) | — |
| Demo (1,78 M model, GPU) | — | 392.051 tok/s eğitim | ✅ (tutarlı) |
| Demo (CPU, `--no-default-features`) | "3 tok/s" | 5.324 tok/s (küçük model) | ✅ (farklı model boyutu) |
| FFI self-test | — | sm_120, NVRTC 36 ms, cuBLAS max diff 0 | ✅ |
| Testler | 75 | 75/75 geçti | ✅ |
| Clippy | temiz | `-D warnings` temiz | ✅ |

`bench`'in ölçtüğü 32.768 token/adım *forward* işidir; gradyanların yalnızca son
micro-batch'ten geldiği gerçeği için bkz. REVIEW.md P0-1 — yani "10.561 tok/s" doğru bir
*işlem* hızı, ama eğitilen model bu token'ların 1/16'sını görüyor.

## 5. HF model kartındaki komutlar çalışmıyor

Model kartı: "`stonefish_en.final.state` ve `data/en/tiny.bpe`'yi yerine koy, sonra
`cargo run --release -- en-gen "Once upon a time" 150 0.8`".

Gerçek: `en-gen` CUDA yolunda state adını `stonefish_en.state` olarak sabitliyor
(`main.rs:1353`). Dosya `stonefish_en.final.state` olduğu için:

```
thread 'main' panicked at src\en_train.rs:490:38: could not read the state: Os { code: 2 ... }
```

Aynı hata `en-eval` için de geçerli: varsayılan state `stonefish_en.state` (`main.rs:1323`).
README §2'deki `en-eval 8 data/en/tiny` komutu da bu yüzden exit 101 veriyor.

Ayrıca `en-tokenize`'ın bastığı öneri ters sırada (`probe.rs:57`):
`en-eval <prefix> <state> <n>` — oysa ayrıştırıcı `en-eval <batches> <corpus> <state>`
(`main.rs:1315-1323`). Öneriyi birebir uygulayan kullanıcı BPE hatası alıyor.

## 6. Sonuç

- İddia edilen **mimari, ağırlıklar, testler ve hız** doğrulandı.
- İddia edilen **BPC/perplexity**, yalnızca 8 batch'lik dilimde doğrulandı; tüm doğrulama
  setinde sonuç daha kötü (2,3258 / 10,23 / 0,6972).
- HF kartındaki ve README'deki **en-gen/en-eval komutları, olduğu gibi çalışmıyor**.
- Eğitimin kendisinde ciddi bir kusur var: **gradyan birikimi çalışmıyor** (REVIEW.md P0-1),
  bu da yayınlanan modelin 2,05 B token'ın 1/16'sıyla (≈128 M token) eğitildiği anlamına
  gelir. Bu, v2.0'ın en büyük fırsatı: düzeltilince aynı donanımda çok daha iyi bir model
  çıkabilir.
