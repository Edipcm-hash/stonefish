# 🐟 StonefishAI

[![CI](https://github.com/Edipcm-hash/stonefish/actions/workflows/ci.yml/badge.svg)](https://github.com/Edipcm-hash/stonefish/actions/workflows/ci.yml)
[![Lisans: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Bağımlılık: 0](https://img.shields.io/badge/dependencies-0-brightgreen.svg)

**Rust ile sıfırdan yazılmış autograd motoru ve dil modeli yığını — SIFIR bağımlılık.**

**222 M parametre · 2,05 milyar token · 75 test · 0 bağımlılık** — tek bir RTX 5070
üzerinde, altında hiçbir ML kütüphanesi yok.

> **Bu nedir:** autograd, tokenizer, transformer ve CUDA çekirdekleri; hepsi elle
> yazıldı ve boş bir `[dependencies]` ile tek tüketici GPU'sunda eğitilip çalışıyor.
>
> **Bu ne değildir:** sohbet asistanı. Model İngilizce metni sürdürür; soruları
> yanıtlamaz ve uydurduğu bilgileri kendinden emin bir dille yazar.

```console
$ cargo tree
stonefish_ai v1.0.0
```

`Tensor`'dan topolojik geri yayılıma, optimizörlerden CUDA çekirdeklerine kadar her
şey bu depoda. CUDA sürücüsü, cuBLAS ve NVRTC çalışma anında `LoadLibraryW` /
`dlopen` ile yükleniyor — `cudarc` bile yok, sadece işletim sisteminin kütüphane
yükleyicisi. CUDA yoksa `--no-default-features` her şeyi CPU'da çalıştırır.

> İngilizce: [README-Eng.md](README-Eng.md) · Ağırlıklar: [StonefishAI/stonefish-222m](https://huggingface.co/StonefishAI/stonefish-222m)
> · Model kartı: [docs/MODEL-CARD.md](docs/MODEL-CARD.md) · Yeniden üretim: [docs/REPRODUCING.md](docs/REPRODUCING.md)

## v2.0 — neler değişti

| RTX 5070'te ölçülen | v1.0 | v2.0 | Değişim |
|---|---|---|---|
| 222 M eğitim adımı (batch 4 × accum 16, ctx 512) | 3,10 s · 10.561 tok/s | **1,94 s · 16.896 tok/s** | **1,6×** |
| 90 saniyelik demo (1,78 M model) | 392.051 tok/s | **507.211 tok/s** | 1,29× |
| Üretim, 400 token | ~142 tok/s | **194 tok/s** | 1,37× |
| Üretim, 900 token (512 bağlamı aşınca) | ~0,4 tok/s | **43,8 tok/s** | **~100×** |
| Doğrulama BPC, 8 batch (belgelenen komut) | 0.6064 | 0.6064 | değişmedi |
| Doğrulama BPC, tam 2,05 M token | 0.6972 | 0.6972 | değişmedi (aynı ağırlıklar) |
| Testler | 75 | **80** | +5 |
| CUDA toolkit olmayan makinede `demo` | panic | **CPU'ya düşüyor** | düzeltildi |

BPC satırlarının değişmemesi bilinçli: v2.0 *kodun nasıl eğittiğini ve çalıştığını*
düzeltiyor, yayınlanan ağırlıkları değiştirmiyor. Sayılar ve komutlar:
[docs/v2/BENCH-Tr.md](docs/v2/BENCH-Tr.md).

Yayınlanan ağacın incelemesi üç eğitim hatası ve birkaç çökme yolu buldu; hepsi
düzeltildi ve regresyon testleriyle kilitlendi (ayrıntı: [REVIEW](docs/v2/REVIEW-Tr.md),
[ölçümler](docs/v2/BENCH-Tr.md), [iddia doğrulama](docs/v2/EVAL-Tr.md)):

- **Gradyan birikimi çalışmıyordu** — parametre gradyanı üreten sekiz GEMM `beta = 0`
  ile yazıyordu, yani `en-train`'deki 16 micro-batch'in 15'i atılıyordu. Yayınlanan
  ağırlıklar bu yüzden ~128 M gradyan token'ı gördü, 2,05 B değil. Düzeltildi
  (`dev_gemm_acc`) ve `tests/accum.rs` ile sabitlendi. **Yayınlanan ağırlıklar bu
  düzeltmeden önce eğitildi; yeni bir eğitimde learning rate yeniden ayarlanmalı**
  (güncelleme artık adım başına 16× daha büyük).
- **Attention dropout geri yayılımı yanlıştı** (maske GEMM'den sonra uygulanıyor,
  `dWo` maskesiz gradyandan hesaplanıyordu) — varsayılan `dropout_p = 0.1` ile her
  adımda hatalı gradyan. FFN dalıyla aynı desene getirildi.
- **Checkpoint Adam momentlerini kaydetmiyordu** ama `adam_t`'yi geri yüklüyordu;
  her resume ~3× learning-rate'lik bir adım atıyordu. SFEN v2 `m`/`v` ve dropout
  tohumunu saklıyor; v1 dosyalar sıfırlanmış adımla yükleniyor.
- **CUDA panikleri bitti**: sürücü + cuBLAS + NVRTC çalışma anında yoklanıyor,
  eksikse CPU yolu kullanılıyor; `default_state()` sayesinde belgelenen
  `en-gen`/`en-eval` komutları yayınlanan `*.final.state` ile çalışıyor.
- **TF32 tensor çekirdekleri** (`cublasGemmEx` + `CUBLAS_COMPUTE_32F_FAST_TF32`):
  222 M eğitim adımı **3,10 s → 1,94 s (1,6×)**, 10,5 k → 16,9 k tok/s; 90 saniyelik
  demo 392 k → 507 k tok/s. `SFISH_TF32=0` tam f32'ye döner.
- **Uzun üretim ~100× hızlı**: KV-cache penceresi bağlam dolunca sekizde bir
  kaydırılıp bir kez yeniden işleniyor (900 token: ~0,4 tok/s → 43,6 tok/s).
- `bench` argümanları doğrulanıyor, boş doğrulama seti sahte bir "val CE = 0.0000"
  yerine hata veriyor, `save_gpt` artık gerçekten atomik.

## Bir bakışta

| | |
|---|---|
| İngilizce GPT (v2, yayınlanan) | **222.331.904** parametre · 2,05 B token · BPC **0.6064** (8 batch) / **0.6972** (tam doğrulama) |
| MNIST MLP | **%98,14** test doğruluğu |
| Hız | 222 M'de **10.772 tok/s** (v1.0) · TF32 ile **16.900 tok/s** (v2.0) |
| GPU-native eğitici | 842 K modelde **244.698 tok/s** (adım başına 28,6×) |
| Testler | **80** — 32 gradyan · 16 çekirdek · 4 denklik/birikim · 2 KV-cache · 5 checkpoint · 21 birim |
| Bağımlılık | **yok** — `cargo tree` tek satır |

## 1. Ne yapabiliyor / ne yapamıyor

**Yapabildikleri** (hepsi ölçüldü):

- **Rakam sınıflandırma** — MNIST'te %98,14 (`train 20 0.5`).
- **İngilizce yazma** — 222,3 M parametre, tam olarak bir epoch = 2,05 B token.
- **Kendini ölçme** — ilk 8 doğrulama batch'inde BPC 0.6064 (32 bin token, belgelenen
  komut); **tam 2,05 M token'lık doğrulama setinde BPC 0.6972**. Manşet sayı küçük ve
  kolay bir dilim — bkz. [docs/v2/EVAL-Tr.md](docs/v2/EVAL-Tr.md).
- **KV-cache ile üretim** — 512 token bağlam, temperature/top-k, O(n) üretim.
- **GPU'da eğitim** — cihazda kalıcı, 10.772 tok/s.
- **Devam etme** — yapılandırma ve sözlük checkpoint içinde, atomik yazma.

**Yapamadıkları:**

- talimat izleme, soru-cevap, çeviri, özetleme veya kod yazma — asistan değil;
- bilgi: "Fransa'nın başkenti neresi?" sorusuna düz metin gelir, cevap gelmez; metin kendinden emin şekilde uydurulur;
- akıl yürütme: aritmetik, mantık zinciri, çok adımlı çıkarım yok;
- modern modellerle yarışma: 222 M parametre / 2,05 B token, parametre başına 9,2 token — önerilenin yarısından az;
- Türkçe: v0.5 Türkçe modeli karakter seviyesinde bir oyuncaktı ve bu sürümün parçası değil;
- 512 token'dan uzun bağlam;
- CPU'da hız: yaklaşık 3 tok/s (GPU yolu 160-185 tok/s);
- PyTorch'u anlamlı şekilde geçme: 222 M'de %2,6 önde, bellekte 1,3 GB geride.

## 2. Hızlı başlangıç

```bash
cargo build --release                        # CUDA'sız makinede: --no-default-features
./target/release/stonefish_ai help

# 90 saniyelik demo: sıfırdan eğitir ve üretir, indirme yok
./target/release/stonefish_ai demo 90

# MNIST MLP -> %98,14
./target/release/stonefish_ai train 20 0.5
./target/release/stonefish_ai eval

# İngilizce GPT (BPE-16k, 222 M)
./target/release/stonefish_ai en-prepare              # BPE öğren, u16 cache kur
./target/release/stonefish_ai en-train 2047457313     # tek GPU'da ~54 saat
./target/release/stonefish_ai en-eval 8 data/en/tiny  # loss / perplexity / BPC
./target/release/stonefish_ai en-gen "Once upon a time" 150 0.8

# Türkçe karakter modeli (v0.5, tarihsel)
./target/release/stonefish_ai gpt-train 6 8
./target/release/stonefish_ai gpt-gen "Aksham erken iner" 300 0.8

# ölçüm
./target/release/stonefish_ai test-gpt-profile
./target/release/stonefish_ai test-matmul-bench
```

Veri depoda tutulmuyor (`.gitignore`):

| Dosya | İçerik | Kaynak |
|---|---|---|
| `data/en/train.txt` | TinyStories v2 + Gutenberg, ~4,1 GB | aşağıdaki komutlar |
| `data/en/valid.txt` | TinyStories valid, ~18 MB | TinyStories |
| `data/turkish.txt` | Türkçe korpus | kendi metniniz |
| `data/*-idx*-ubyte` | MNIST | yann.lecun.com |

```powershell
$b = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main"
Invoke-WebRequest "$b/TinyStoriesV2-GPT4-train.txt" -OutFile data/en/train.txt
Invoke-WebRequest "$b/TinyStories-valid.txt"        -OutFile data/en/valid.txt

huggingface-cli download sedthh/gutenberg_english --repo-type dataset --local-dir data/gb
python tools/parquet_to_text.py
Get-Content data/gb/books.txt | Add-Content data/en/train.txt
```

Yayınlanan model **iki korpusu birlikte** gördü (bir epoch = 2,05 B token); sadece
TinyStories ile eğitim daha küçük ve daha kötü bir model verir. Bu dosyadaki her
sayı yeniden üretilebilir — [docs/REPRODUCING.md](docs/REPRODUCING.md).

## 3. Ölçülen sonuçlar

Makine: **RTX 5070 (12 GB), 32 GB DDR5, MSI Trident AS**, Windows. Tüm sayılar boşta
duran kartta, fp32 ve TF32 kapalı alındı; GPU'yu başka bir süreçle paylaşmak ölçümü
bozar.

| Model | Adım süresi | Hız |
|---|---|---|
| 842 K (GPU-native) | 4,2 ms | **244.698 tok/s** |
| 842 K (CPU + cuBLAS) | 120,8 ms | 8.476 tok/s |
| **222 M, v2 (GPU-native)** | **3,04 s** | **10.772 tok/s** |

İngilizce v2, ayrılmış kümede (32.768 token):

| Metrik | Değer | Rastgele taban |
|---|---|---|
| val loss | **2.0227** nat/token | 9.7041 |
| perplexity | **7.56** | 16.384 |
| BPC | **0.6064** bit/karakter | 2.909 |

Dağıtım dışı (bu README'nin metni, 20.514 token): loss **4.5849**, BPC **3.2914**
(kendi tabanı 6.966). Doğrulama kaybının eğitim kaybından düşük olmasının iki nedeni
var: karışımın ~%77'si Gutenberg, doğrulama ise yalnızca TinyStories; dropout da
değerlendirmede kapalı.

PyTorch ile karşılaştırma — aynı GPU, aynı mimari, aynı batch:

| Uygulama | tok/s | ms/adım | VRAM |
|---|---|---|---|
| **StonefishAI** | **10.772** | 3.042 | 8,40 GB |
| PyTorch (`scaled_dot_product_attention`) | 10.502 | 3.120 | 7,10 GB |
| PyTorch (naif attention) | 9.996 | 3.278 | 7,60 GB |

222 M'de fark %2,6 ve bellek 1,3 GB geride: bu boyutta iki taraf da aynı GEMM'lerle
sınırlı. 35,7 M'de aynı karşılaştırma **1,79×** idi (20.487'e karşı 10.810 tok/s).

![StonefishAI ve PyTorch](docs/comparison.png)

## 4. Mimari

![Tek ileri geçiş](docs/architecture.png)

| Dosya | Satır | Sorumluluk |
|---|---|---|
| [src/tensor.rs](src/tensor.rs) | 182 | 2B matris, `Rc<RefCell>` tensor, xorshift RNG |
| [src/autograd.rs](src/autograd.rs) | 1106 | 19 op, topolojik `backward()`, fused attention |
| [src/transformer.rs](src/transformer.rs) | 290 | RMSNorm, SwiGLU, RoPE, GPT (CPU referansı) |
| [src/gpu_train.rs](src/gpu_train.rs) | 1467 | cihazda kalan eğitici, elle yazılmış ileri/geri |
| [src/bpe.rs](src/bpe.rs) | 313 | byte-level BPE, 16.128 birleşim |
| [src/corpus.rs](src/corpus.rs) | 306 | u16 disk cache, akışlı pencere okuyucu |
| [src/checkpoint.rs](src/checkpoint.rs) | 400 | checkpoint biçimi, atomik yazma |
| [src/main.rs](src/main.rs) | 1739 | 27 modlu CLI, eğitim döngüleri, duman testleri |
| src/sys/ (6 dosya) | 1415 | kendi FFI'mizle CUDA sürücüsü, cuBLAS ve NVRTC |
| [kernels/stonefish.cu](kernels/stonefish.cu) | 711 | 33 CUDA çekirdeği |

`src/` altında **10.349 satır Rust**, ayrıca 2.322 satır test ve 711 satır CUDA.

Tasarım kararları, tek satırda:

- **Satır paketleme, `Tensor3D` yok** — `(B,S,D)` aslında `(B·S,D)`; attention dışındaki her şey zaten satır bazlı, böylece tek `backward()` gerçek bir batch'i kapsıyor.
- **Fused causal attention** — bölme, ölçekleme, maskeleme, softmax ve geri yayılımı tek düğüm; dışarıda yanlış birleştirilemezler.
- **Row-major GEMM, cuBLAS ile** — sütun-major düzen `transa`/`transb` ile ifade edilir, transpoze hiç maddileşmez.
- **nvcc değil NVRTC** — makinede host C++ derleyicisi yok; cihaz kodu çalışma anında derlenir (~100-300 ms, bir kez) ve PTX `target/gpu-cache/` altında saklanır.
- **İki eğitici, tek arayüz** — CPU autograd referans (8.476 tok/s), cihazda kalan yol hızlı olan (244.698 tok/s); denklik testleri ikisini bağlı tutar.
- **u16 + disk penceresi** — 2 B token `usize` olarak 16 GB RAM isterdi; cache token başına 2 bayt, eğitim 4 KB-1 MB'lık pencereler okur.
- **Karakter yerine BPE-16k** — aynı bağlam 4,7× daha fazla metni kapsar; artımlı çift sayımı 16 bin birleşimi 7 saniyede öğrenir.

Okuma sırası: `tensor.rs`, `autograd.rs`, `transformer.rs`, `gpu_train.rs`, `sys/`;
`tests/gradcheck.rs` her op'un gradyanını merkezi farkla yeniden hesaplar.

## 5. Testler

**75 test** CUDA derlemesinde, **55**'i CUDA'sız derlemede — kalan 20 test çekirdek
karşılaştırması ve cihaz eğiticisi olduğu için GPU ister.

```bash
cargo test --release                        # CUDA yolu
cargo test --release --no-default-features  # CPU yolu
```

32 gradyan testi (her op, analitik ve nümerik), 33 çekirdek ve device GEMM modu CPU
referansına karşı, GPU eğiticisi CPU autograd'a karşı (her gradyan ve 5 Adam adımı),
KV-cache tam ileri geçişe karşı (5e-8 fark), beş checkpoint bozulma senaryosu ve 18
birim testi.

## 6. Bilinen sınırlar

- **Pencere dolunca KV-cache sıfırlanır** — 512 token'a kadar O(n), sonrası token başına O(n·512).
- **512 token bağlam** — daha uzun metin pencere kaydırması ister; model fazlasını hiç görmedi.
- **Sadece fp32** — bf16 yok; modeli 12 GB'da ~250 M'de tutan da bu.
- **Gradient checkpointing yok** — aktivasyonlar saklanıyor, daha büyük model sığmıyor.
- **Parametre başına 9,2 token** — önerilen ~20'nin yarısı; bu bir bütçe kararıydı.
- **Tek GPU, tek iş parçacıklı CPU yolu** — veri-paralel veya `rayon` yolu yok.
- **SFT/DPO yok** — model metni sürdürür, asistan gibi davranmaz.
- **Sadece İngilizce** — Türkçe model bu sürümün parçası değil.
- **Senkron checkpoint yazımı** — 848 MB, 500 adımda bir koşuyu 1-2 saniye durduruyor.
- **Tek dizi üretimi** — batch yok, speculative decoding yok.

## 7. Yol haritası

v1.0 bitti: BPC 0.6064, PyTorch eşliği 1.8e-05, KV-cache tam ileri geçişle 5e-8
farkta. v1.5 yeni bir mimari değil, aynı modelin mühendisliği.

| # | İş | Neden | Süre |
|---|---|---|---|
| A1 | **bf16 karma duyarlılık** | aynı 12 GB'da 2× hız veya 2× model; loss scaling gerekmez | 1-2 hafta |
| A2 | VRAM farkını kapatma | 8,40 GB'a karşı PyTorch 7,10: parçalı cross-entropy, tampon yeniden kullanımı | 3-5 gün |
| A3 | Ring-buffer KV-cache | 512 token sonrası sabit bellek | 2-3 gün |
| A4 | Gradient checkpointing | **400 M model** için yer, %20-30 yavaşlama | ~1 hafta |
| B1 | Checkpoint v3, tek dosya | yapılandırma + sözlük + birleşimler + ağırlıklar tek `.sfa` | 2-3 gün |
| B2 | Örnekleme: tekrar cezası, top-p | algılanan kalitede en ucuz kazanç | 1 gün |
| C1 | Ayrılmış Gutenberg kümesi | karışımın %77'si Gutenberg, doğrulama sadece TinyStories | 2 gün |

Hedefler: **≥ 20.000 tok/s**, **≤ 7,5 GB**, **400 M** model, tek checkpoint dosyası
ve **79** test. v1.5 tek GPU ve sıfırdan yazma ilkesini korur; SFT/DPO, çoklu GPU,
hazır modeli ince ayar ve FlashAttention kopyalamak bilinçli olarak kapsam dışı.
12 GB'lık tek kartta fp32 ile tavan ~250-300 M parametre ve ~4 B token; yani varış
noktası dürüst bir dil modeli, asistan değil.

## 8. Dizin yapısı

```
StonefishAI/
├── Cargo.toml            # sürüm 1.0.0, boş [dependencies], cuda özelliği (varsayılan)
├── LICENSE               # MIT
├── CHANGELOG.md          # sürüm notları
├── README-Tr.md          # Türkçe
├── README-Eng.md         # İngilizce
├── README.md             # dil seçici
├── kernels/
│   └── stonefish.cu      # 711 satır, 33 CUDA çekirdeği (NVRTC ile derlenir)
├── src/                  # 28 dosya, 10.349 satır
│   ├── autograd.rs       # 19 op, topolojik backward()
│   ├── sys/              # kendi CUDA FFI'miz (1.415 satır)
│   ├── gpu_train.rs      # GPU-native eğitici
│   ├── en_train.rs       # İngilizce LM eğitimi ve değerlendirme
│   ├── bpe.rs            # byte-level BPE-16k
│   └── ...               # tensor, transformer, trainer, checkpoint, corpus
├── tests/                # 6 dosya, 75 test (2.322 satır)
├── examples/             # bpe_bench.rs, grad_probe.rs
├── tools/                # 15 Python aracı: ölçüm, grafik, koruma, yayın kapısı
├── docs/                 # MODEL-CARD, REPRODUCING, RELEASE, SAMPLES,
│                         #   HF kartı, report.json, 7 grafik
├── .github/workflows/    # CI: 5 iş (CPU, CUDA, sıfır bağımlılık, doküman, dil)
├── data/                 # (git dışı) MNIST + korpuslar
└── runs/                 # (git dışı) eğitim manifestleri
```

`src/sys/` kendi CUDA FFI'miz: sürücü, cuBLAS ve NVRTC çalışma anında
`LoadLibraryW`/`dlopen` ile yüklenir. Test sayısı özellik kümesine bağlı:
CUDA ile 75, CUDA'sız 55.

## 9. Sıfır bağımlılık nasıl çalışıyor

`[dependencies]` boş; GPU erişimi tamamen kendi FFI katmanımızdan:

```
src/sys/mod.rs    LoadLibraryW (Windows) / dlopen (Linux) + GetProcAddress,
                  fonksiyon işaretçileri tembel çözülür (OnceLock)
src/sys/cuda.rs   cuInit, cuCtxCreate, cuMemAlloc/HtoD/DtoH/Memset,
                  cuModuleLoadData, cuModuleGetFunction, cuLaunchKernel
src/sys/cublas.rs cublasCreate, cublasSetStream, cublasSgemm,
                  cublasSgemmStridedBatched
src/sys/nvrtc.rs  nvrtcCreateProgram, nvrtcCompileProgram, nvrtcGetPTX
```

- **Derleme anında CUDA SDK yok** — import kütüphanesi yok, `build.rs` yok.
- **Zarif düşüş** — `LoadLibraryW` `None` dönerse her şey CPU'da çalışır.
- **Denetlenebilir** — aynı API'nin üzerine kuran bir crate'in soyutlamaları yerine 1.415 satır FFI.
- **Doğrulanmış** — `test-ffi` ayırma, kopyalama, PTX yükleme, çekirdek başlatma ve cuBLAS SGEMM'i CPU referanslarına karşı kontrol eder (fark **0.0**).

Çekirdek argümanları `cuLaunchKernel`'e adresle verilen `u64` yuvalara yazılır:
tahsis yok, kopya yok.

## 10. Nasıl yapıldı

Beş ay elle (XOR → softmax → MNIST → tokenizer → attention → GPT → CUDA), ardından
üç günlük denetim ve sağlamlaştırma: **0 → 75 test**, duvar saatiyle 46,6× hızlanma,
`cudarc`'tan kendi FFI'mize geçiş (`cargo tree` tek satır), v2 mimarisi ve tek kartta
2 milyar token'lık koşu. Denetim **23 sorun** buldu — 19 kod hatası ve 4 süreç
sorunu — ve her biri artık bir test, bir profil veya bir ölçümle kilitli; CI'daki
koruma kontrolleri bu kuralı uygular.

| | 15 Haziran (v0.6) | Bugün |
|---|---|---|
| Testler | 0 | **75** |
| Bağımlılıklar | 4 crate | **0** |
| En büyük model | 842 K parametre | **222 M** |
| Veri | 2,87 M karakter | **2,05 B token** |
| Yayınlanan model | — | **222 M · BPC 0.6064** |

## 11. Lisans ve atıf

Kod ve ağırlıklar için **MIT**. Eğitim verisi yeniden dağıtılmıyor ve kendi
lisansını koruyor: TinyStories (CDLA-Sharing-1.0) ve Project Gutenberg (ABD'de kamu
malı) — `data/` bu yüzden `.gitignore` içinde.

```bibtex
@software{stonefishai2026,
  title  = {StonefishAI: a language model from scratch in Rust with zero dependencies},
  author = {Edipcm-hash},
  year   = {2026},
  url    = {https://github.com/Edipcm-hash/stonefish}
}
```
