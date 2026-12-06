# stonefish_ai v2.0 — Faz 0: kod incelemesi ve doğrulanmış bulgular (REVIEW)

Turkish | [English](REVIEW.md)

Tarih: 2026-12-04 · Klon: `D:\work\stonefish` @ `73fd0b4` · Dal: `v2.0`
İnceleme yöntemi: 9.500 satır kaynak üç bağımsız incelemeden geçti (autograd/trainer,
CUDA yolu, CLI/IO) ve **her P0 bulgu bu makinede deneyle doğrulandı**. Doğrulanmamış
maddeler "(kod düzeyi)" olarak işaretli.

---

## P0 — Eğitimin doğruluğunu bozan hatalar

### P0-1. Gradyan birikimi çalışmıyor: 16 micro-batch'ten 15'i atılıyor

- **Yer:** `src/gpu.rs:70` (`dev_gemm` → `beta = 0.0`), `src/gpu_train.rs:749-767`
  (`forward_backward_with`), `src/en_train.rs:314-315` (`zero = micro == 0`).
- **Ne oluyor:** Sekiz parametre-gradyan GEMM'i (`wq`, `wk`, `wv`, `wo`, `ff_gate`,
  `ff_up`, `ff_down`, `tok_emb`) `beta = 0` ile yazıldığı için her micro-batch öncekini
  **ezıyor**. `zero_grads` yalnızca micro=0'da çağrılıyor, ama sıfırlamama birikim
  sağlamıyor: gradyan = son micro-batch'in gradyanı × `loss_scale`.
- **Deney (bu makine):** `examples/accum_check.rs` — iki micro-batch, ikincisi
  `zero_grads=false`:
  ```
  ||g_accum - (g1+g2)|| / scale = 1.42e0
  ||g_accum - g2||      / scale = 0.00e0   ← tam olarak son micro-batch
  ```
  → **birikim yok.**
- **Etki:** Varsayılan `en-train` (batch 4 × accum 16 = 32.768 token/adım) aslında
  2.048 token'lık gradyanla, üstelik `1/16` ölçekle güncelliyor. README'nin "2,05 B token,
  tam bir epoch" iddiası, gradyanın gördüğü veri açısından ≈**128 M token** demek.
  Norm gamma'ları ise `add_inplace` ile biriktiği için 16× fazla güncelleniyor — yani
  parametre grupları arasında da tutarsız ölçek var. `bench`'in ölçtüğü tok/s bu yüzden
  doğru ama yanıltıcı: işlem yapılıyor, o işlem eğitime girmiyor.
- **Düzeltme:** `dev_gemm`'e `beta` parametresi ekle; sekiz parametre-gradyan çağrısında
  `!zero_grads` iken `beta = 1.0` geç (ya da her adımda bir kez sıfırla ve hepsinde
  `beta = 1.0` kullan). `loss_scale` zaten `1/accum`, doğru ortalama için yeterli.
- **Doğrulama:** regresyon testi `tests/accum.rs` (bu bulgunun kendisi test edilmeli).

### P0-2. Dropout backward'ı attention dalında yanlış (varsayılan `dropout_p = 0.1`)

- **Yer:** `src/gpu_train.rs:1201-1228`; doğru örnek FFN dalı `1090-1126`.
- **Ne oluyor:** Forward'da `attn = dropout(attn·wo)`. Geriye doğru doğrusu, gelen gradyanı
  **önce** maskelemek (`m ⊙ dh`), sonra `dwo = attnᵀ·(m⊙dh)` ve `dattn = (m⊙dh)·woᵀ`
  hesaplamak. Kod ise `dattn = m ⊙ (dh·woᵀ)` yapıyor (maske GEMM'den sonra) ve `dwo`'yu
  maskesiz `dh` ile hesaplıyor. Maske sağdan çarpımla yer değiştirmediği için ikisi de
  hatalı; hata `dV/dQ/dK`, `dln1`, `dh[l]` ve tüm `dWq/k/v`'ye yayılıyor.
- **Neden testler yakalamadı:** `tests/gpu_train_equiv.rs` `dropout_p = 0` ile koşuyor.
- **Düzeltme:** FFN dalındaki deseni birebir kopyala: `dtod(tmp_a, &dh_lo[l])`,
  `dropout_backward(tmp_a, ...)`, sonra `tmp_a`'yı hem `dwo` hem `dattn` için kullan.
- **Doğrulama:** `dropout_p = 0.5` iken GPU backward'ı, aynı maskeyle CPU referansına
  karşı test edilmeli (maske tohumu sabitlenebilir hale getirilmeli).

### P0-3. Checkpoint Adam momentlerini kaydetmiyor, ama `adam_t`'yi geri yüklüyor

- **Yer:** `src/gpu_train.rs:614-654` (`save_state`), `685-736` (`load_state`).
- **Ne oluyor:** Dosyada ağırlıklar + `adam_t` var; `m`/`v` yok. Yüklemede `m = v = 0`,
  `t` ise eski değerden devam ediyor → ilk adımda `m̂/√v̂ ≈ 3,16·|g|`, yani `lr`'nin ~3×
  fazlası ve işaret benzeri dev bir adım. 500 ademde bir checkpoint alındığı için her
  resume'da loss sıçraması ve bozulmuş moment tahmini oluşur.
- **Düzeltme (kısa vade):** yüklemede `adam_t = 0` yap (dürüst "sıfırdan Adam" davranışı).
  **Doğrusu:** `m` ve `v`'yi de yaz (format v2), ayrıca `drop_seed` ve örnekleyici
  tohumunu kaydet — şu an her resume farklı bir veri akışıyla devam ediyor.
- **Doğrulama:** `tests/checkpoint.rs`'e "resume sonrası ilk adımın büyüklüğü" testi.

---

## P1 — "Clone'la çalıştır" yolunu kıran hatalar (hepsi bu makinede üretildi)

| # | Belirti | Yer | Neden |
|---|---|---|---|
| P1-1 | Sürücü var, CUDA toolkit yok → `panicked at gpu.rs:44: cublasCreate` | `gpu.rs:14` `HAS_CUDA = cfg!(feature="cuda")` | Derleme zamanı sabit; runtime probu yok. `demo`, `eval`, `gpt-*` hepsi aynı şekilde ölüyor. `help` ise "GPU path: available" diyor. |
| P1-2 | `en-gen` / `en-eval` HF ağırlığıyla çalışmıyor (`could not read the state`) | `main.rs:1323`, `1353` | Varsayılan state adı `stonefish_en.state`, yayınlanan dosya `stonefish_en.final.state`. CPU dalında doğru fallback var, CUDA dalında yok. |
| P1-3 | `en-tokenize`'ın bastığı komut panic'liyor | `probe.rs:13,57` | Argüman sırası ters: `en-eval <prefix> <state> <n>` yazıyor, ayrıştırıcı `<batches> <corpus> <state>` bekliyor. |
| P1-4 | `eval` / `predict` dosya adı vermeyen panic ile ölüyor | `nn.rs:100-110`, `main.rs:714-723` | `assert_eq!` ile format doğrulaması; hata mesajında yol yok, "önce `train` çalıştır" ipucu yok. |
| P1-5 | `bench --vocab 1` sıfıra bölme | `main.rs:1234` | `i % (vocab - 1)`; argüman doğrulaması yok. |
| P1-6 | Küçük korpusta `gpt-train` "val CE = 0.0000 ✅ new best" yazıp eğitilmemiş modeli kaydediyor | `main.rs:214-225`, `trainer.rs:135` | `n_val = 0` olunca `eval_loss` boş kümede `0.0` döndürüyor, `0.0 < ∞` olduğu için "iyileşti" sayılıyor. |
| P1-7 | `save_gpt` atomik değil (README "atomic writes" diyor) | `checkpoint.rs:42-79` | `File::create` ile doğrudan hedefe yazıyor; kesintide eski checkpoint de gider. `save_state` (SFEN) ise doğru: `.tmp` → `sync_all` → `rename`. |

---

## P2 — Performans (ölçülmüş/hesaplanmış fırsatlar)

| # | Fırsat | Yer | Beklenen kazanç |
|---|---|---|---|
| P2-1 | **TF32/tensor core'lar hiç açılmıyor.** Yalnızca `cublasSgemm` bağlı; `cublasSetMathMode(..., CUBLAS_TF32_TENSOR_OP_MATH)` tek satırlık iş. | `gpu.rs:40-50`, `cublas.rs` | GEMM'lerde **2,5–4×**; bf16'ya geçilirse 4–6× |
| P2-2 | **Adım başına ~25.000 sürücü çağrısı**: attention'da kafa başına GEMM (katman başına 48), art arda `copy+add` yerine tek kernel, hot loop'ta 272 ayırma/serbest bırakma, her launch'ta `cuModuleGetFunction` + `cuCtxSetCurrent`. | `gpu_train.rs:930-978/1231-1326`, `820/1189/1409`, `gpu.rs:241-245` | Adım süresinde **1,5–2×** |
| P2-3 | **Decode yolu**: token başına ~677 op, 64 KB bloklayan D2H, 16.384 elemanlı host sıralaması, bağlam dolunca her token'da 512'lik pencereyi baştan işleme. | `kv_cache.rs:223-262,357`, `en_train.rs:536-578` | Kısa metinde **3–5×**; 512 token sonrası **~100×** |
| P2-4 | CPU autograd: `backward()` kirli grafiği yeniden tohumluyor (ikinci `backward()` yanlış gradyan: 24 vs 12) | `autograd.rs:579` | doğruluk + belgelenen sözleşme |
| P2-5 | CPU: softmax/CE'de çift `exp`, RoPE'de eleman başına `powf/sin/cos`, weight tying'de her adımda `(V,d)` transpoze | `autograd.rs:237/259/430/715`, `transformer.rs:263` | CPU adımında toplam **~2×** |
| P2-6 | `no_grad` yok: her ara tensör için boş gradyan matrisi ayrılıyor; eval/üretim tam grafik kurup atıyor | `autograd.rs:92` | eval/üretimde bellek ve zaman |
| P2-7 | `Matrix::random` `seed=0`'da dejenere; `scale` std değil genişlik (init ~3,5× dar) | `tensor.rs:54-58` | eğitim dinamiği |

Not: P2-1/P2-2 ölçümleri `bench` ile doğrulanmalı; şu anki 3.103 ms/adım referans.

---

## Doğrulanmış sağlam olanlar

- **75/75 test geçiyor**, `cargo clippy -- -D warnings` temiz, `cargo fmt` uyumlu.
- **Gradyan matematiği doğru:** 32 gradcheck testi (RoPE, RMSNorm, causal attention,
  sparse CE ↔ dense CE), GPU↔CPU gradyan/eğri denkliği.
- **SFEN001 checkpoint yazımı gerçekten atomik** (`.tmp` → `sync_all` → `rename`),
  blok sırası permütasyonu testle korunuyor.
- **FFI sağlam:** `test-ffi` sm_120'de driver + cuBLAS + NVRTC'yi doğruluyor (max diff 0).
- **Bellek/veri hattı disiplinli:** korpus parça parça işleniyor, tüm dosya RAM'e alınmıyor.
- **Dokümantasyon dürüst:** "asistan değil", "uydurur", "CPU'da yavaş" ifadeleri kodla tutarlı.

---

## Faz 1 planı (bu raporun uygulaması)

1. `dev_gemm` beta + birikim düzeltmesi + `tests/accum.rs`.
2. Attention dropout backward'ı FFN desenine hizala + maskesi sabitlenebilir test.
3. Checkpoint: `adam_t = 0` (geçici) / `m`+`v` (kalıcı) + resume testi.
4. Runtime CUDA probu (`has_cuda()`), `help` çıktısı, anlaşılır hata + `exit 1`;
   CI'a "sürücü var, NVRTC yok" regresyonu.
5. `default_state()` yardımcısı (`final.state` öncelikli), `probe.rs` ipucu düzeltmesi.
6. `bench` argüman doğrulaması, `eval_loss` boş küme davranışı, `save_gpt` atomik yazım.
7. `docs/v2/BENCH.md`: düzeltmelerden önce/sonra aynı komutlarla ölçüm.

**Kabul kriteri:** 75+ test geçer, `demo 90` GPU ve CPU'da çalışır, `en-eval` hem 8 batch
hem tam set için sayı üretir, `en-gen` HF dosyasıyla çalışır, hiçbir belgelenmiş komut
panic'lemez.
