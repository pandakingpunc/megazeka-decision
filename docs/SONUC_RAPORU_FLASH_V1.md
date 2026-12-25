# Megazeka-Decision Flash v1 — Eğitim ve Değerlendirme Raporu (2026-12-24)

## 1. Özet
**Megazeka-Decision Flash v1**, yalnızca İngilizce eğitilmiş [`Mapika/decider-2b`](https://huggingface.co/Mapika/decider-2b) (`Qwen/Qwen3.5-2B-Base`, 1,88B, Apache 2.0) karar modelinin CC BY-SA 4.0'dan tamamen arındırılmış Türkçe soft-label karar verisi (14.422 eğitim satırı) üzerinde **Colab Pro NVIDIA L4 (`bf16`)** LoRA (`r=32`, `alpha=64`) ince ayarıyla elde edilen ilk sürümdür.

- **Alan içi test (`test_in`, 1.349 soru):** Doğruluk **%73,91 → %82,88 (+8,97 puan)**, Soft NLL **1,3588 → 0,7023** (kalibreli **0,6886**, −%49,3), Brier **0,2992 → 0,1474** (kalibreli **0,1432**, −%52,1), **ECE 0,1475 → 0,0310 (4,8× iyileşme)**.
- **Bağımsız kör Türkçe test (`kor_test`, 100 sıfır-sızıntı özgün soru):** Doğruluk **%82,00 → %86,00 (+4,00 puan)**, Soft NLL **0,7814 → 0,4688 (−%40,0)**, Brier **0,2350 → 0,1464 (−%37,7)**, ECE **0,0816 → 0,0483 (−%40,8)**.
- **Şık sırası simetrisi (`simetri_test`, 36 ters şık çifti):** Ters şık doğruluğu **%88,89 → %91,67 (+2,78 puan)**, seçim tutarlılığı (`symmetry_choice_match`) **%94,44 (34/36) → %97,22 (35/36)**, en kötü L1 sapması (`symmetry_max_l1`) **1,4671 → 0,2512** (kalibreli **0,2037**, **7,2× düşüş**).

## 2. Eğitim Ortamı ve Hiperparametreler
- **Donanım ve Yazılım:** Google Colab Pro **NVIDIA L4 (22,0 GB VRAM)**, 53 GB RAM, PyTorch `2.14.1+cu130`, `transformers 5.27.1`, `fla-core==0.6.2` + `flash-linear-attention==0.6.2` (`Triton 3.8.0`).
  - *Not:* `fla-core==0.6.2` olmadan `Qwen3_5ForCausalLM` GatedDeltaNet katmanları saf PyTorch döngüsüne düşer; `fla-core` Triton çekirdeği kurulduğunda `chunk_gated_delta_rule` yedeği kalkmış ve kararlı adım süresi **~5,45 sn/adım** (~54 dk/epoch) olmuştur.
- **LoRA ve Optimizasyon:** `r=32`, `alpha=64`, `dropout=0.05`, hedef modüller `['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj', 'out_proj']` (`24.182.784 / 1.906.007.872` = **%1,27** eğitilebilir parametre, `train_lm_head=False`, slot-only `lm_head` projeksiyonu).
- **Veri ve Paketleme:** `train_all_clean.jsonl` (14.422 satır), `val.jsonl` (1.371 satır), `max_qs_per_pack=6`, `score_mode="both"`, `max_ctx_tokens=2560`, `max_tokens_per_microbatch=4096`, `grad_accum=4`, `lr=1e-4` (warmup %5, kosinüs sönüm), `grad_clip=1.0`, `brier_w=0.25`, her epoch taze seçenek permütasyonu.
- **Toplam Aşama 2 Süresi:** `9952.5s` (~2 saat 46 dakika, CPU `bf16` merge dahil).

### Epoch İlerlemesi (`train_history.json`)
| Epoch | Train Loss | Val Loss | Val CE | Val Brier | Val Acc | Süre | Not |
|---:|---:|---:|---:|---:|---:|---:|---|
| 0 (Taban) | — | 0,9689 | 0,9132 | 0,2225 | %76,66 | 137,4s | `Mapika/decider-2b` (`egit_flash` paketli val) |
| 1 | 0,6367 | 0,5171 | 0,4889 | 0,1128 | %84,32 | 3256,4s | En iyi (`lora_best`) |
| 2 | 0,4740 | 0,5021 | 0,4756 | 0,1062 | %84,83 | 3239,2s | En iyi (`lora_best`) |
| **3** | **0,4107** | **0,4963** | **0,4706** | **0,1027** | **%84,61** | **3262,3s** | **Seçilen en iyi (`lora_best`, `val_loss` en düşük)** |

## 3. Ana Karşılaştırma (`reports/baz_decider2b.json` vs `reports/flash_v1.json`)
Tüm ölçümler tek tek (`score_mode="isolated"`) yapılmıştır.

| Split (N) | Model / Mod | Doğruluk | Soft NLL | Hard NLL | Brier | ECE (10-bin) | TVD |
|---|---|---:|---:|---:|---:|---:|---:|
| **`val` (1.371)** | Taban `Mapika/decider-2b` | %76,37 | 1,2038 | 0,8351 | 0,2561 | 0,1234 | 0,2462 |
| | **Flash v1 — Ham (`T=1,0`)** | **%84,25** | 0,6815 | **0,4883** | 0,1276 | **0,0330** | **0,1627** |
| | **Flash v1 — Kalibreli (`by_type`)** | **%84,25** | **0,6669** | 0,5053 | **0,1238** | 0,0743 | 0,1809 |
| **`test_in` (1.349)** | Taban `Mapika/decider-2b` | %73,91 | 1,3588 | 0,9566 | 0,2992 | 0,1475 | 0,2742 |
| | **Flash v1 — Ham (`T=1,0`)** | **%82,88** | 0,7023 | **0,4991** | 0,1474 | **0,0310** | **0,1777** |
| | **Flash v1 — Kalibreli (`by_type`)** | **%82,88** | **0,6886** | 0,5189 | **0,1432** | 0,0691 | 0,1942 |
| **`kor_test` (100)** | Taban `Mapika/decider-2b` | %82,00 | 0,7814 | 0,5830 | 0,2350 | 0,0816 | 0,1956 |
| | **Flash v1 — Ham (`T=1,0`)** | **%86,00** | **0,4688** | **0,3823** | **0,1464** | **0,0483** | **0,1621** |
| | **Flash v1 — Kalibreli (`by_type`)** | **%86,00** | 0,4767 | 0,4034 | 0,1474 | 0,0684 | 0,1912 |
| **`simetri_test` (36)** | Taban `Mapika/decider-2b` | %88,89 | 0,7856 | 0,5433 | 0,1996 | 0,1157 | 0,1518 |
| | **Flash v1 — Ham (`T=1,0`)** | **%91,67** | **0,3889** | **0,2837** | **0,1131** | **0,1356** | **0,1383** |
| | **Flash v1 — Kalibreli (`by_type`)** | **%91,67** | 0,4220 | 0,3384 | 0,1225 | 0,1605 | 0,1969 |

### Soru Türüne Göre Kırılım (`test_in` & `kor_test`, Ham `T=1,0`)
| Split | Tür (N) | Taban Acc | **Flash v1 Acc** | Fark | Taban Brier → **Flash Brier** | Taban ECE → **Flash ECE** |
|---|---|---:|---:|---:|---:|---:|
| `test_in` | `choice` (533) | %74,86 | **%82,36** | **+7,50** | 0,3254 → **0,1764** | 0,1684 → **0,0451** |
| `test_in` | `noul` (538) | %84,39 | **%92,94** | **+8,55** | 0,2311 → **0,0985** | 0,1129 → **0,0122** |
| `test_in` | `score` (278) | %51,80 | **%64,39** | **+12,59** | 0,3805 → **0,1866** | 0,1908 → **0,0935** |
| `kor_test` | `choice` (36) | %88,89 | **%88,89** | 0,00 | 0,1744 → **0,1348** | 0,0909 → **0,0693** |
| `kor_test` | `noul` (43) | %83,72 | **%93,02** | **+9,30** | 0,2399 → **0,0860** | 0,1479 → **0,0420** |
| `kor_test` | `score` (21) | %66,67 | **%66,67** | 0,00 | 0,3287 → **0,2897** | 0,1431 → **0,1335** |

### Şık Sırası Simetri Tutarlılığı (`kor_test` `choice` vs `simetri_test`, 36 çift)
| Model / Mod | Eşleşen Çift | `symmetry_choice_match` | `symmetry_mean_l1` | `symmetry_max_l1` |
|---|---:|---:|---:|---:|
| Taban `Mapika/decider-2b` | 36 | %94,44 (34/36) | 0,0725 | 1,4671 |
| **Flash v1 — Ham (`T=1,0`)** | 36 | **%97,22 (35/36)** | **0,0616** | **0,2512** |
| **Flash v1 — Kalibreli (`by_type`)** | 36 | **%97,22 (35/36)** | 0,0688 | **0,2037** |

### Kör Test Beceri Kırılımı (`kor_test`, 100 soru — Ham `T=1,0`)
- **Belirgin sıçramalar:** `grammar` **0/4 → 3/4** (Brier `1,5095 → 0,3938`), `coding` **6/7 → 7/7**, `problem_solving` **3/4 → 4/4**, `instruction_following` **3/5 → 4/5**, `summarization` **1/2 → 2/2**.
- **Tam skor (%100) alan alanlar:** `reading_qa` (9/9), `tool_calling` (8/8), `coding` (7/7), `problem_solving` (4/4), `translation` (4/4), `messy_data` (3/3), `general` (2/2), `policy_gate` (2/2), `summarization` (2/2), `assistant_judge` (1/1), `odd_inputs` (1/1).
- **Kalan zayıf alanlar (Pro / v1.1 hedefleri):** `factuality_score` (0/2; tabanda 1/2), `risk_score` (1/3), `security` (2/4), `routing_score` (1/2) ve `nli` (8/9; tabanda 9/9).

## 4. Kalibrasyon Bulgusu (`T=1,0` vs `temperature_by_type`)
`val` (1.371 satır) üzerinde `soft_nll` minimize edilerek bulunan sıcaklıklar:
- `temperature` (global): **`1.20521`**
- `temperature_by_type`: **`choice=1.25862`**, **`noul=1.14271`**, **`score=1.09260`**

**Önemli gözlem:** Eğitim zaten **Soft CE + 0,25 × Brier** kaybıyla yumuşak öğretmen dağılımları üzerinde yapıldığı için **ham model (`T=1,0`) doğrudan çok iyi kalibrelidir** (`test_in ECE = 0,0310`, `kor_test ECE = 0,0483`). `T > 1` yumuşatması öğretmen yumuşak dağılımlarına yakınsamayı hafifçe iyileştirirken (`test_in` soft_nll `0,7023 → 0,6886`, Brier `0,1474 → 0,1432`), keskin doğruluk tabanlı güven kalibrasyonunda (`ECE`) ve tek-doğrulu `kor_test` üzerinde `T=1,0` daha keskin ve tutarlıdır. Bu nedenle `decider_config.json` her iki kullanımı destekleyecek biçimde belgelenmiştir: keskin karar/güven eşiği için `T=1,0`, öğretmen-dağılımı uyumu için `temperature_by_type` önerilir.

## 5. Üretilen Artefaktlar ve GGUF Durumu
- **Yerel repo (`reports/` & gitignored `artifacts/flash_v1/`):**
  - `reports/baz_decider2b.json`, `reports/flash_v1.json`
  - `artifacts/flash_v1/lora_best/` (`adapter_model.safetensors` 96,8 MB + `adapter_config.json` + tokenizer dosyaları)
  - `artifacts/flash_v1/decider_config.json`, `train_history.json`, `parity_report.json`, `DONE.json`
- **Google Drive & Hugging Face GGUF (`pandakingpunc/megazeka-decision-flash-GGUF`):**
  - `megazeka-decision-flash-v1-F16.gguf` (**3,78 GB**, 3.775.706.784 bayt, SHA-256 `6500c16502e3c652532b5510aaec91517611d7bcf5788974a2200f10f4632b30`)
  - `megazeka-decision-flash-v1-Q8_0.gguf` (**2,01 GB**, 2.012.015.584 bayt, SHA-256 `76901c74deb660216dbab3d2c7d36d63da8daf758d239b089dcea3491a1a024d`)
  - `megazeka-decision-flash-v1-Q4_K_M.gguf` (**1,29 GB**, 1.285.213.152 bayt, SHA-256 `73bc1b100427143370aae8444c82030cb266a207ab7df1a7abde2dd36c3ea981`)
  - `decider_config.json` ve `gguf_verify.json`
- **Canlı Yerel GGUF Doğrulaması (`reports/gguf_verify.json`, 2026-12-25):**
  Colab'da `llama-cpp-python` kurulu olmadığı için atlanan GGUF parity kontrolü, yayın öncesi yerelde **NVIDIA RTX 4060 (8 GB, CUDA 12.4)** + `llama-server` (`scripts/dogrula_gguf.py`) üzerinde `kor_test` (100) + `simetri_test` (36) tamamında ham (`T=1,0`, `score_mode="isolated"`) olarak doğrulandı:

| Format | `kor_test` Acc | `kor` Soft NLL | `kor` Brier | `kor` ECE | `simetri_test` Acc | `sym_choice_match` | `sym_max_l1` | 136 Soru Süre |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PyTorch `bf16` *(referans)* | %86,00 | 0,4688 | 0,1464 | 0,0483 | %91,67 | %97,22 (35/36) | 0,2512 | — |
| **`F16` GGUF** | **%87,00** | **0,4712** | **0,1479** | **0,0508** | **%91,67** | **%97,22 (35/36)** | 0,2721 | 16,28 sn |
| **`Q8_0` GGUF** | **%87,00** | 0,4740 | 0,1504 | 0,0601 | **%91,67** | **%97,22 (35/36)** | **0,2526** | 13,20 sn |
| **`Q4_K_M` GGUF** | **%85,00** | 0,4849 | 0,1550 | 0,0716 | **%91,67** | %94,44 (34/36) | 0,3891 | **11,63 sn** |
