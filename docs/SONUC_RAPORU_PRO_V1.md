# Megazeka-Decision Pro v1 — Eğitim, Değerlendirme ve Canlı GGUF Raporu (2026-12-26)

## 1. Özet
**Megazeka-Decision Pro v1**, [`t-tech/T-Decision-1-4B`](https://huggingface.co/t-tech/T-Decision-1-4B) (`Qwen3_5ForConditionalGeneration`, 5,17B toplam = 4,84B bağsız `lm_head` dil modeli + 0,33B dondurulmuş görüntü kodlayıcı, `is_causal=False` çift yönlü tam dikkat, Apache 2.0, Decision Index 0.4.1 Full Score `58,00` / Public `68,48`) tabanının CC BY-SA 4.0'dan tamamen arındırılmış ve Flash v1'in zayıf alanları için +240 özgün Türkçe örnekle takviye edilmiş **14.662 satırlık** soft-label karar verisi üzerinde **Colab Pro NVIDIA L4 (`bf16`)** LoRA (`r=32`, `alpha=64`) ince ayarıyla elde edilen büyük kardeş sürümdür.

- **Alan içi test (`test_in`, 1.349 soru):** Doğruluk **%85,99 → %89,62 (+3,63 puan; Flash v1 `%82,88`'e göre +6,74 puan)**, Soft NLL **0,7063 → 0,5467 (−%22,6)**, Brier **0,1094 → 0,0694 (−%36,6; Flash v1'in yarısından az)**, geçerli şık olasılık kütlesi (`mean_label_mass`) **%1,71 → %99,98 (58× artış)**.
- **Bağımsız kör Türkçe test (`kor_test`, 100 sıfır-sızıntı özgün soru):**
  - PyTorch `bf16` ham (`T=1,0`): **%95,00 → %98,00 (98/100; Flash v1 `%86,00`'a göre +12,00 puan)**! `choice` **36/36 (%100)**, `noul` **43/43 (%100)**, `score` **19/21 (%90,48)**; Brier **0,0354 → 0,0098 (−%72,3; Flash v1 `0,1464`'e göre 14,9× düşüş)**!
  - Yerel RTX 4060 `llama-server` native `POST /v1/systemone`: **`Q8_0`** **%98,00** (Brier **0,0095**, 55,4 ms/soru), **`Q4_K_M` + `mmproj-BF16`** **%99,00 (99/100)** (Brier **0,0126**, 54,6 ms/soru)!
- **Şık sırası simetrisi (`simetri_test`, 36 ters şık çifti):** Ters şık doğruluğu **%94,44 → %100,00 (36/36)**, seçim tutarlılığı (`symmetry_choice_match`) **%100,00 (36/36)**, `symmetry_mean_l1 = 0,0204` (`Q8_0` GGUF'ta **0,0175**, `max_l1 = 0,0912`).
- **Native `llama.cpp` `/v1/systemone` ve Çok-Kipli Hazırlık:** `Q8_0` (5,16 GB) ve `Q4_K_M` (3,10 GB) GGUF dosyalarına tensör SHA-256'sı korunarak `qwen35.decision.type = "pplx-decider"`, `qwen35.attention.causal = false` ve `tdecision_systemone.jinja` eklendi; yerel `llama-server` `b12651` üzerinde `output_modalities: ["decisions"]` (ve `mmproj-BF16` 0,68 GB ile `input_modalities: ["text", "image", "video"]`) sıfır ek kodla doğrudan çalıştı.

## 2. Taban Model Seçimi ve Veri Takviyesi
### Taban Model Gerekçesi (`t-tech/T-Decision-1-4B`)
Decision Index 0.4.1 (406 model, 2026-12-21) denetiminde Apache 2.0, `llama.cpp` GGUF/System One uyumu, RTX 4060 (8 GB) sığma ve İngilizce dışı kalibrasyon kriterleriyle 4B–12B adayları kıyaslandı (`T-Decision-1-4B`, `Mapika/decider-4b`, `HAL-X-AI/THX-02`, `Cloudflare/clef-flash` 9,4B, `Mapika/decider-12b`):
- **`t-tech/T-Decision-1-4B`** (5,17B, Apache 2.0), Full Score **`58,00`** / Public **`68,48`** ile kendisinden 2–3× büyük 9B/12B açık modelleri geride bırakıyor; çift yönlü (`is_causal=False`) 8 tam-dikkat + 24 GatedDeltaNet hibrit katmanıyla çok küçük KV önbelleği tüketiyor, tek ileri geçişte tüm `score` düzeylerini puanlıyor (`isolated` yaması gerektirmiyor) ve dondurulmuş görüntü kodlayıcısını (`mmproj-BF16`) koruyor.

### Veri Takviyesi ve Sıfır Sızıntı Denetimi (`data/processed_pro/denetim_raporu_pro.json`)
Flash v1 raporunda belirlenen zayıf Türkçe karar becerileri için `scripts/ozgun_pro_uret.py` ile **+240 özgün Türkçe satır** (`data/ozgun/ozgun_pro_train.jsonl`, CC BY-NC-SA 4.0) eklendi:
- Beceri dağılımı: `factuality_score` (48), `risk_score` (48), `security` (48), `routing_score` (24), `nli` (22), `pragmatics` (14), `routing` (12), `coding` (6), `assistant_judge` (6), `grammar` (5), `policy_gate` (4), `tool_calling` (3).
- Soru tipi dengesi: `score` 132 (0–3 düzeyleri `33 / 33 / 31 / 35`), `choice` 58, `noul` 50 (`25/50 = %50,0` doğru).
- Birleşik eğitim seti (`train_pro_all_clean.jsonl`): **14.662 satır** (1.335 belge; 393 toplam `megazeka_original` satırı; **0 CC BY-SA**, **0 `bad_probs`**).
- `val.jsonl` (1.371 satır) ve `test_in.jsonl` (1.349 satır), Flash v1 ile **baytı baytına aynı** tutuldu (adil karşılaştırma).
- Sızıntı denetimi: `doc_id_overlap = 0`, `exact_state_overlap = 0`, `near_dup_jaccard_ge_050 = 0` (`max_jaccard = 0,1972` vs `kor_test`, `0,0400` vs `val`, `0,0429` vs `test_in`).

## 3. Eğitim Ortamı ve Hiperparametreler
- **Donanım ve Yazılım:** Google Colab Pro **NVIDIA L4 (22,0 GB VRAM)**, Yüksek RAM (53 GB), PyTorch + `transformers >= 5.27` (otomatik indirilen derlenmiş `flash-linear-attention` + `causal_conv1d` CUDA/Triton çekirdekleri).
- **Mimari ve Çift Yönlü Dikkat Koruma:** `AutoModelForImageTextToText` (`bf16`), görüntü kulesi tamamen donduruldu. `enable_bidirectional_full_attention` ile 8 tam-dikkat katmanı `is_causal=False` ve hibrit `{"full_attention": mask, "linear_attention": pad_mask}` biçiminde doğrulandı; `batch=2` parity koruyucusu `max_diff = 0,0625` (1-ULP `bf16`) ile geçti.
- **LoRA ve Optimizasyon (`training/egit_pro.py`):** `r=32`, `alpha=64`, `dropout=0,05`, yalnız `language_model` içindeki 152 doğrusal katman (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `out_proj`, `gate_proj`, `up_proj`, `down_proj` — `47.579.136 / 5.222.543.872` = **%0,91** eğitilebilir parametre; `vision_tower` ve `lm_head` donduruldu).
- **Kayıp ve Ağırlıklandırma (`training/format_tdecision.py`):** T-Decision-1 ile bayt uyumlu kompakt JSON `State:`, Qwen3.5 sohbet şablonu (`enable_thinking=False`) ve `oss-new256-ascii-v1` (`A..JU`) etiket haritası. Kayıp: **Tam sözlük (`V=248.320`) Soft Cross-Entropy + `0,5 × Brier`** (izinli şıklar üstünden), `ozgun_weight = 2,5`, `lr = 5e-5` (warmup + kosinüs), `max_batch = 6`, `grad_accum = 4`, `2 epoch` (`2.156` adım, `~12,0 sn/adım`).

### Epoch İlerlemesi (`artifacts/pro_v1/train_history.json`)
| Epoch | Train Loss | Val Loss | Val CE | Val Brier | Val Acc | Val Label Mass | Süre | Not |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0 (Taban) | — | 5,6456 | — | — | %84,76 | %1,75 | — | `t-tech/T-Decision-1-4B` (Türkçe şık kütlesi dağınık) |
| 1 | 0,7590 | 0,5165 | 0,4887 | 0,0555 | %89,93 | %99,89 | 13.385,7s | En iyi (`lora_best`) |
| **2** | **0,4725** | **0,5081** | **0,4815** | **0,0533** | **%90,37** | **%99,98** | **13.436,2s** | **Seçilen en iyi (`lora_best`, `val_loss` en düşük)** |

> **Önemli mimari bulgu (`mean_label_mass`):** Taban `T-Decision-1-4B` modeli İngilizce karar görevlerinde güçlü olsa da Türkçe metin+soru karşısında tüm 248K sözlük içindeki olasılık kütlesinin yalnızca **%1,75'ini** geçerli şık etiketlerine (`A..JU`) toplayabiliyordu (kalan %98+ başka tokenlara sızıyordu). Full-vocab Soft CE + `0,5 × Brier` ince ayarı daha 100. adımda bu kütleyi **%99,57**'ye, 2. epoch sonunda ise **%99,98**'e kilitledi.

## 4. Ana Karşılaştırma (`Flash v1` vs Taban `T-Decision-1-4B` vs `Pro v1`)
Tüm Pro ölçümleri `reports/baz_tdecision4b.json` ve `reports/pro_v1.json` kaynaklıdır; tüm soru tipleri (`choice`, `noul`, `score`) tek ileri geçişte puanlanmıştır.

| Split (N) | Model / Mod | Doğruluk | Soft NLL | Hard NLL | Brier | ECE (10-bin) | TVD | Label Mass |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`val` (1.371)** | Flash v1 — Ham (`T=1,0`) | %84,25 | 0,6815 | 0,4883 | 0,1276 | 0,0330 | 0,1627 | — |
| | Taban `T-Decision-1-4B` | %84,76 | 0,6834 | 0,3941 | 0,1124 | **0,0242** | 0,1625 | %1,75 |
| | **Pro v1 — Ham (`T=1,0`)** | **%90,23** | 0,5182 | **0,3028** | 0,0580 | 0,0590 | **0,1020** | **%99,98** |
| | **Pro v1 — Kalibreli (`by_type`)** | **%90,23** | **0,5171** | 0,3131 | **0,0574** | 0,0704 | 0,1055 | **%99,98** |
| **`test_in` (1.349)** | Flash v1 — Ham (`T=1,0`) | %82,88 | 0,7023 | 0,4991 | 0,1474 | 0,0310 | 0,1777 | — |
| | Taban `T-Decision-1-4B` | %85,99 | 0,7063 | 0,3718 | 0,1094 | **0,0205** | 0,1649 | %1,71 |
| | **Pro v1 — Ham (`T=1,0`)** | **%89,62** | 0,5467 | **0,3201** | 0,0694 | 0,0611 | **0,1091** | **%99,98** |
| | **Pro v1 — Kalibreli (`global`, `T=1,0555`)** | **%89,62** | **0,5447** | 0,3300 | **0,0686** | 0,0723 | 0,1121 | **%99,98** |
| **`kor_test` (100)** | Flash v1 — Ham (`T=1,0`) | %86,00 | 0,4688 | 0,3823 | 0,1464 | **0,0483** | 0,1621 | — |
| | Taban `T-Decision-1-4B` | %95,00 | 0,3174 | 0,1275 | 0,0354 | 0,0631 | 0,0796 | %2,42 |
| | **Pro v1 — Ham (`T=1,0`)** | **%98,00** | **0,2450** | **0,1067** | **0,0098** | 0,0788 | **0,0425** | **%99,99** |
| | **Pro v1 — Kalibreli (`by_type`)** | **%98,00** | 0,2488 | 0,1184 | 0,0111 | 0,0885 | 0,0486 | **%99,99** |
| **`simetri_test` (36)** | Flash v1 — Ham (`T=1,0`) | %91,67 | 0,3889 | 0,2837 | 0,1131 | 0,1356 | 0,1383 | — |
| | Taban `T-Decision-1-4B` | %94,44 | 0,3005 | 0,0760 | 0,0377 | **0,0527** | 0,0666 | %3,54 |
| | **Pro v1 — Ham (`T=1,0`)** | **%100,00** | **0,2047** | **0,0696** | **0,0049** | 0,0652 | **0,0314** | **%99,99** |

### Soru Türüne Göre Kırılım (`test_in` & `kor_test`, Ham `T=1,0`)
| Split | Tür (N) | Flash v1 Acc | Taban 4B Acc | **Pro v1 Acc** | Taban → **Pro Brier** |
|---|---|---:|---:|---:|---:|
| `test_in` | `choice` (533) | %82,36 | %86,68 | **%91,37** (+4,69) | 0,1238 → **0,0757** |
| `test_in` | `noul` (538) | %92,94 | %92,75 | **%95,17** (+2,42) | 0,0760 → **0,0524** |
| `test_in` | `score` (278) | %64,39 | %71,58 | **%75,54** (+3,96) | 0,1466 → **0,0903** |
| `kor_test` | `choice` (36) | %88,89 | %94,44 | **%100,00 (36/36)** | 0,0343 → **0,0050** |
| `kor_test` | `noul` (43) | %93,02 | %100,00 | **%100,00 (43/43)** | 0,0186 → **0,0014** |
| `kor_test` | `score` (21) | %66,67 | %85,71 | **%90,48 (19/21)** | 0,0716 → **0,0355** |

### Kör Test Beceri Kırılımı (`kor_test`, 100 soru — Ham `T=1,0`)
- **22 becerinin 20'sinde %100 doğruluk:** `assistant_judge` (1/1, Brier `0,1817 → 0,0069`), `coding` (7/7), `documents` (5/5), `factuality_score` (2/2, Flash `0/2` idi; Brier `0,1839 → 0,0254`), `general` (2/2), `grammar` (4/4, Brier `0,0990 → 0,0012`), `instruction_following` (5/5), `messy_data` (3/3, Brier `0,0714 → 0,0018`), `nli` (9/9), `odd_inputs` (1/1; taban `0/1` idi), `policy_gate` (2/2), `pragmatics` (8/8; taban `7/8` idi, Brier `0,0618 → 0,0046`), `problem_solving` (4/4), `reading_qa` (9/9), `risk_score` (3/3; Flash `1/3` idi), `routing` (10/10), `security` (4/4; Flash `2/4` idi), `sentiment_score` (5/5; taban `3/5` idi), `tool_calling` (8/8), `translation` (4/4).
- **Yalnızca 2 hata (ikisi de komşu `score` kademesi sınırında):**
  1. `kor_score_01` (`routing_score`, `score`): Hedef `[0,02, 0,55, 0,40, 0,03]` (1 ile 2 arası 55/40 kıl payı yumuşak dağılım); model (`Q8_0`) `[0,0349, 0,3904, 0,5370, 0,0377]` üretti (Brier yalnızca `0,0179`).
  2. `kor_kalite_02` (`summarization`, `score`): Hedef `[0,005, 0,015, 0,13, 0,85]`; model (`Q8_0`) `[0,0120, 0,1171, 0,4675, 0,4034]` ile 2 ve 3 arasında dengeli kaldı (hiçbir zıt uç/ciddi hata yok).

### Şık Sırası Simetri Tutarlılığı (`kor_test` `choice` vs `simetri_test`, 36 çift)
| Model / Format | Eşleşen Çift | `symmetry_choice_match` | `symmetry_mean_l1` | `symmetry_max_l1` |
|---|---:|---:|---:|---:|
| Flash v1 — Ham (`T=1,0`) | 36 | %97,22 (35/36) | 0,0616 | 0,2512 |
| Taban `T-Decision-1-4B` | 36 | %100,00 (36/36) | 0,0123 | 0,0992 |
| **Pro v1 — PyTorch `bf16` (Ham)** | 36 | **%100,00 (36/36)** | 0,0204 | 0,1132 |
| **Pro v1 — `Q8_0` GGUF (`/v1/systemone`)** | 36 | **%100,00 (36/36)** | **0,0175** | **0,0912** |
| **Pro v1 — `Q4_K_M` GGUF (`/v1/systemone`)** | 36 | **%100,00 (36/36)** | 0,0206 | 0,1043 |

## 5. Kalibrasyon Bulgusu (`artifacts/pro_v1/pro_config.json`)
`val` (1.371 satır) üzerinde `soft_nll` minimize edilerek bulunan sıcaklıklar zaten 1,0'a son derece yakındır:
- `temperature` (global): **`1.05551`**
- `temperature_by_type`: **`choice=1.05551`**, **`noul=1.01646`**, **`score=1.09493`**

`Full-vocab Soft CE + 0,5 × Brier` kaybı modeli doğal olarak kalibreli eğittiği için **`T=1,0` (ham mod)** `kor_test` ve `simetri_test` üzerinde en keskin ve en düşük Brier'lı sonuçları verir; `pro_config.json` içinde varsayılan öneri `"recommended_temp_mode": "raw"` olarak kaydedilmiştir.

## 6. Canlı Yerel RTX 4060 GGUF Doğrulaması (`reports/gguf_verify_pro.json`)
Üretilen GGUF dosyaları (`convert_hf_to_gguf.py --no-mtp` + `graft_systemone_metadata` + `llama-quantize`), yerel **NVIDIA RTX 4060 (8 GB VRAM)** üzerinde `llama-server` (`build 12651`, `-ngl 99 -c 4096 -b 4096 -ub 4096`) ile doğrudan **native `POST /v1/systemone`** uç noktasından canlı test edildi (`scripts/dogrula_gguf_pro.py`):

| Format | Boyut | RTX 4060 Toplam VRAM* | Yükleme | `kor_test` Acc | `kor` Soft NLL | `kor` Brier | `simetri_test` Acc | `sym_match` | `sym_max_l1` | 136 Soru Süre |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PyTorch `bf16` *(referans)* | ~9,7 GB | — | — | %98,00 | 0,2450 | 0,0098 | %100,00 | %100,00 (36/36) | 0,1132 | — |
| **`Q8_0` GGUF** | **5,16 GB** | **6.488 MiB** | 5,17 sn | **%98,00 (98/100)** | **0,2445** | **0,0095** | **%100,00 (36/36)** | **%100,00 (36/36)** | **0,0912** | **7,54 sn (55,4 ms/s)** |
| **`Q4_K_M` GGUF + `mmproj-BF16`** | **3,10 + 0,68 GB** | **5.455 MiB** | 4,19 sn | **%99,00 (99/100)** | 0,2503 | 0,0126 | **%100,00 (36/36)** | **%100,00 (36/36)** | 0,1043 | **7,42 sn (54,6 ms/s)** |

*\*Ölçülen `nvidia-smi` toplam GPU VRAM'idir (Windows masaüstü ~1.100 MiB dahil); saf model yükü `Q4_K_M + mmproj` için ~4,35 GiB, `Q8_0` için ~5,39 GiB'dır. `Q4_K_M` + `mmproj-BF16` `GET /models` yanıtında `input_modalities: ["text", "image", "video"]`, `output_modalities: ["decisions"]` olarak tanınmıştır.*

> **Hız gözlemi:** Pro v1 (`5,17B`), Flash v1 (`1,88B`, `11,63–13,20 sn`) karşısında 2,7× daha büyük olmasına rağmen 136 soruyu **7,42–7,54 saniyede** bitirdi (**~1,6× daha hızlı**). Bunun nedeni `T-Decision-1` mimarisinin 21 `score` sorusunu 4 ayrı evet/hayır geçişi yerine **tek ileri geçişte** puanlaması ve 24/32 katmanın doğrusal GatedDeltaNet olmasıdır.

### Doğrulanmış Dosya SHA-256 Özetleri (`artifacts/gguf_pro/` & Google Drive)
- `megazeka-decision-pro-v1-Q8_0.gguf` (`5.157.839.136` bayt): `8951a77853e423fd41e623996b43bcd5493399bd97754fa0801e40c94a555292`
- `megazeka-decision-pro-v1-Q4_K_M.gguf` (`3.098.831.136` bayt): `c773f27e82395703ed1fe939388bcb352d56acd8c1a1f3c1a44a0d0d6df91483`
- `mmproj-megazeka-decision-pro-v1-BF16.gguf` (`675.568.672` bayt): `d16cf0ece511b1dfc82987c9615c22e5ed905fec276a5b31d90172b7ffb54e3b`
- `artifacts/pro_v1/lora_best/adapter_model.safetensors` (`190,36 MB`) + `pro_config.json` + `train_history.json`

## 7. Yazar ve Lisans
- **Yazar:** Mustafa Karatüm — ORCID: [0009-0006-7053-2872](https://orcid.org/0009-0006-7053-2872)
- **Kod:** MIT (`LICENSE`) · **Ağırlıklar ve özgün Türkçe karar verisi:** CC BY-NC-SA 4.0 · **Taban atfı:** `t-tech/T-Decision-1-4B` (Apache 2.0, `NOTICE`).
