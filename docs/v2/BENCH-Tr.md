# stonefish_ai v2.0 — ölçüm raporu (BENCH)

Turkish | [English](BENCH.md)

Tarih: 2026-12-04 · RTX 5070 12 GB · CUDA 13.5 · Windows 11 25H2 · Rust 1.100
Tüm sayılar aynı komutla, aynı makinede, `--release` ile alındı.

## 1. Eğitim adımı — 222M model (batch 4 × accum 16, ctx 512 = 32.768 token/adım)

`stonefish_ai bench --steps 20`

| Sürüm | Adım süresi | Hız | Not |
|---|---|---|---|
| v1.0 (yayınlanan) | 3,103 s | 10.561 tok/s | referans |
| v2.0, TF32 kapalı | 3,107 s | 10.545 tok/s | çekirdek önbelleği tek başına ölçülebilir kazanç getirmedi |
| **v2.0, TF32 açık** | **1,939–1,972 s** | **16.612–16.896 tok/s** | **1,58–1,60×** |

TF32, `cublasSetMathMode` yerine `cublasGemmEx` + `CUBLAS_COMPUTE_32F_FAST_TF32` ile
açıldı (`cublasSetMathMode(TF32)` CUDA 13'te `CUBLAS_STATUS_NOT_SUPPORTED` veriyor,
bu yol ilk denemede tüm GEMM'leri kırdı — bu yüzden Ex yolu + otomatik geri düşüş var).

**Sayısal eşlik:** 20 adımlık aynı eğitimde son kayıp TF32 açık 6,1107 / kapalı 6,1148
(fark %0,07). TF32 sadece eğitim girişlerinde (`en-train`, `bench`, `demo`) açılır;
`en-eval` ve GPU↔CPU eşdeğerlik testleri tam f32 kalır. `SFISH_TF32=0` ile kapatılır.

## 2. Demo — 1,78M model, 90 saniye

| Sürüm | Ölçülen hız | Planlanan adım |
|---|---|---|
| v1.0 | 392.051 tok/s | 17.595 |
| v2.0 (TF32) | **506.994 tok/s** | 24.008 |

Küçük modelde darboğaz hâlâ kernel launch'ları; kazanç 1,29× ile sınırlı.

## 3. Üretim (KV-cache)

`en-gen "Once upon a time" <n> 0.8`

| n | v1.0 | v2.0 |
|---|---|---|
| 400 token | ~142 tok/s | **194 tok/s** |
| 900 token | **~0,4 tok/s** (bağlam dolunca HER token'da 512'lik pencere baştan işleniyordu) | **43,6 tok/s** |

Bağlam dolduğunda pencere artık sekizde bir kaydırılıp **bir kez** yeniden işleniyor;
900 token'da ölçülen 43,6 tok/s, eski davranışa göre ~100× iyileşme. Ayrıca top-k
seçimi 16.384 elemanlı tam sıralama yerine `select_nth_unstable_by` (O(n)) kullanıyor.

## 4. Değerlendirme (değişmedi — sayılar doğrulama amaçlı)

`en-eval <batches> data/en/tiny stonefish_en.final.state`

| batch | token | loss | ppl | BPC |
|---|---|---|---|---|
| 2 | 8.192 | 1,8025 | 6,07 | 0,5404 |
| 8 | 32.768 | 2,0227 | 7,56 | **0,6064** (README'deki sayı) |
| 32 | 131.072 | 2,2707 | 9,69 | 0,6807 |
| 500 | 2.048.000 | 2,3258 | 10,23 | 0,6972 |

GPU değerlendirme yolu, saf CPU referansıyla birebir aynı sonucu veriyor
(2 batch: CPU 1,8025 = GPU 1,8025; CPU tepe RAM 9,8 GB) — yani fark eval yolunda
değil, doğrulama setinin ilk 32 bin token'ının kolay olmasında.

## 5. Testler

| | v1.0 | v2.0 |
|---|---|---|
| Test sayısı | 75 | **80** |
| Geçen | 75 | **80** |
| clippy `-D warnings` | temiz | temiz |
| `cargo fmt --check` | temiz | temiz |

Yeni testler: `tests/accum.rs` (parametre başına gradyan birikimi), `tests/state_roundtrip.rs`
(checkpoint v1/v2, Adam momentleri), `tests/tf32_gemm.rs` (TF32 ↔ f32 toleransı).

## 6. Donanım sınırları (hatırlatma)

- 12 GB VRAM: 222M f32 eğitim ~8 GB; **500M ancak bf16 + 8-bit Adam ile sığar**.
- PCIe 5.0 ×16, 672 GB/s teorik bant genişliği; üretim hâlâ bant genişliği sınırlı
  (222M f32 = 889 MB/token → roofline ~756 tok/s, ölçülen 194 tok/s ≈ %26).
- GPU yük altında 160 W / 66 °C / 2857 MHz — termal veya güç kısıtı yok.
