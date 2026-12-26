# Megazeka-Decision (Türkçe Karar Modelleri — Flash & Pro)

**Megazeka-Decision**, metin üretmek yerine tek bir ileri geçişte (*single forward pass*) bir **durum/bağlam** (`state`) ile **tipli soruları** (`choice`, `noul` evet/hayır, `score` sıralı puanlama) okuyup her seçenek için **kalibre edilmiş olasılık dağılımı** döndüren Türkçe karar modelleri ailesidir.

## Aile Planı ve Yayın Bağlantıları
- **Megazeka-Decision Flash v1** *(yayında — 2026-12-25)*:
  - **Hugging Face LoRA (`CC BY-NC-SA 4.0`):** [`pandakingpunc/megazeka-decision-flash`](https://huggingface.co/pandakingpunc/megazeka-decision-flash)
  - **Hugging Face GGUF (`F16` / `Q8_0` / `Q4_K_M`, `CC BY-NC-SA 4.0`):** [`pandakingpunc/megazeka-decision-flash-GGUF`](https://huggingface.co/pandakingpunc/megazeka-decision-flash-GGUF)
  - **Hugging Face Özgün Veri & Kör Test (`CC BY-NC-SA 4.0`):** [`pandakingpunc/megazeka-decision-tr`](https://huggingface.co/datasets/pandakingpunc/megazeka-decision-tr)
  - **Taban model:** [`Mapika/decider-2b`](https://huggingface.co/Mapika/decider-2b) (`Qwen/Qwen3.5-2B-Base`, 1,88B, Apache 2.0, saf `Qwen3_5ForCausalLM` ağırlığı, GGUF uyumlu).
  - **Eğitim:** Colab Pro L4 (`bf16`, `fla-core==0.6.2` Triton hızlandırmalı, ~2 saat 46 dk), PEFT LoRA (`r=32`, `alpha=64`, %1,27 eğitilebilir parametre), Soft Cross-Entropy + Brier kalibrasyon kaybı, her epoch taze seçenek permütasyonu, yalnız `val` üzerinde tür bazlı sıcaklık kalibrasyonu (`choice=1.2586`, `noul=1.1427`, `score=1.0926`), `F16` (3,78 GB) / `Q8_0` (2,01 GB) / `Q4_K_M` (1,29 GB) GGUF ihracı.
  - **Sonuç özeti (Ham `T=1,0` / Kalibreli — ayrıntılar: [`docs/SONUC_RAPORU_FLASH_V1.md`](docs/SONUC_RAPORU_FLASH_V1.md)):**
    - `test_in` (1.349 soru): Doğruluk **%73,91 → %82,88 (+8,97 puan)** · Soft NLL `1,3588 → 0,7023` (`0,6886` cal) · Brier `0,2992 → 0,1474` (`0,1432` cal) · **ECE `0,1475 → 0,0310` (4,8× iyileşme)**
    - `val` (1.371 soru): Doğruluk **%76,37 → %84,25 (+7,88 puan)** · ECE `0,1234 → 0,0330`
    - `kor_test` (100 sıfır-sızıntı özgün Türkçe soru): Doğruluk **%82,00 → %86,00 (+4,00 puan)** (`noul` **%83,72 → %93,02**, `grammar` **0/4 → 3/4**) · Soft NLL `0,7814 → 0,4688` · Brier `0,2350 → 0,1464` · ECE `0,0816 → 0,0483`
    - `simetri_test` (36 ters şık): Doğruluk **%88,89 → %91,67** · Seçim tutarlılığı **%94,44 → %97,22 (35/36)** · En kötü L1 sapması `1,4671 → 0,2512` (`0,2037` cal)
    - **Yerel GGUF canlı doğrulaması (`reports/gguf_verify.json`, RTX 4060 CUDA, 136 soru):** `F16` ve `Q8_0` `kor_test` **%87,00** / `simetri` **%91,67** / simetri tutarlılığı **%97,22 (35/36)**; `Q4_K_M` (1,29 GB) `kor_test` **%85,00** / `simetri` **%91,67** (**11,63 sn**).
- **Megazeka-Decision Pro v1** *(yayında — 2026-12-26)*:
  - **Hugging Face LoRA (`CC BY-NC-SA 4.0`):** [`pandakingpunc/megazeka-decision-pro`](https://huggingface.co/pandakingpunc/megazeka-decision-pro)
  - **Hugging Face GGUF + `mmproj` (`Q8_0` / `Q4_K_M` / `mmproj-BF16`, native `/v1/systemone`, `CC BY-NC-SA 4.0`):** [`pandakingpunc/megazeka-decision-pro-GGUF`](https://huggingface.co/pandakingpunc/megazeka-decision-pro-GGUF)
  - **Hugging Face Özgün Veri & Kör Test (v2.0 — 529 satır, `CC BY-NC-SA 4.0`):** [`pandakingpunc/megazeka-decision-tr`](https://huggingface.co/datasets/pandakingpunc/megazeka-decision-tr)
  - **Taban model:** [`t-tech/T-Decision-1-4B`](https://huggingface.co/t-tech/T-Decision-1-4B) (`Qwen3_5ForConditionalGeneration`, 5,17B = 4,84B bağsız `lm_head` + 0,33B dondurulmuş görüntü kodlayıcı, `is_causal=False`, Apache 2.0, Decision Index 0.4.1 Full `58,00`).
  - **Eğitim:** Colab Pro L4 (`bf16`, 2 epoch, `14.662` satır = Flash verisi + `240` özgün zayıf-alan takviyesi), LoRA (`r=32`, `alpha=64`, %0,91 eğitilebilir parametre), tam-sözlük Soft CE + `0,5 × Brier`, `ozgun_weight=2,5`, `Q8_0` (5,16 GB) / `Q4_K_M` (3,10 GB) / `mmproj-BF16` (0,68 GB) GGUF + native `llama.cpp` `/v1/systemone` metadata.
  - **Sonuç özeti (Ham `T=1,0` — ayrıntılar: [`docs/SONUC_RAPORU_PRO_V1.md`](docs/SONUC_RAPORU_PRO_V1.md)):**
    - `test_in` (1.349 soru): Doğruluk **%85,99 → %89,62 (+3,63 puan; Flash v1'e göre +6,74 puan)** · Soft NLL `0,7063 → 0,5467` · Brier `0,1094 → 0,0694` · `mean_label_mass` `%1,71 → %99,98`
    - `val` (1.371 soru): Doğruluk **%84,76 → %90,23 (+5,47 puan)** · Brier `0,1124 → 0,0580`
    - `kor_test` (100 sıfır-sızıntı özgün Türkçe soru): Doğruluk **%95,00 → %98,00 (98/100; Flash v1'e göre +12,00 puan)** (`choice` **36/36**, `noul` **43/43**, `score` **19/21**) · Soft NLL `0,3174 → 0,2450` · **Brier `0,0354 → 0,0098` (Flash v1'e göre 14,9× düşüş)**
    - `simetri_test` (36 ters şık): Doğruluk **%100,00 (36/36)** · Seçim tutarlılığı **%100,00 (36/36)** · `symmetry_mean_l1 = 0,0204`
    - **Yerel GGUF canlı doğrulaması (`reports/gguf_verify_pro.json`, RTX 4060 CUDA, native `POST /v1/systemone`, 136 soru):** **`Q8_0`** (5,16 GB) `kor_test` **%98,00** (Brier **0,0095**), `simetri` **%100,00**, `sym_max_l1 = 0,0912`, **7,54 sn (55,4 ms/soru)**; **`Q4_K_M` + `mmproj-BF16`** (3,10 + 0,68 GB) `kor_test` **%99,00 (99/100)**, `simetri` **%100,00**, **7,42 sn (54,6 ms/soru)** (`input_modalities: ["text","image","video"]`, `output_modalities: ["decisions"]`).

## Veri ve Lisans Denetimi Özeti
Ayrıntılı tablo ve SHA-256 doğrulamaları: [`docs/VERI_DENETIMI.md`](docs/VERI_DENETIMI.md).
- Açık temel: [`cisimcik/turkish-decisions-max-19k`](https://huggingface.co/datasets/cisimcik/turkish-decisions-max-19k) (18.853 ham satır).
- **CC BY-SA 4.0 arındırması:** `turkish-nlp-suite/ForumSohbetleri` (1.864 satır), CC BY-NC-SA 4.0 ile uyumsuz olduğu için tüm splitlerden tamamen çıkarılmıştır.
- **Özgün Türkçe ekler (`CC BY-NC-SA 4.0`):** `data/ozgun/ozgun_train.jsonl` (153 satır — `score`, `pragmatics`, `tool_calling`, `security`, `routing`, `nli`), bağımsız kör test `eval/kor_test.jsonl` (100 dengeli Türkçe soru; `noul` 22/43 evet, sıfır belge/metin sızıntısı) ve şık-sırası simetri testi `eval/simetri_test.jsonl` (36 `choice` ters sıra çifti).
- **Splitler (`document_id` bazlı sıfır sızıntı):**
  - `train_all_clean.jsonl`: **14.422** satır (1.095 belge; atıflı ODC-By 1.0 FineWeb eğitim satırları dahil, dahili %8,8 İngilizce replay)
  - `train_strict_cc.jsonl`: **10.092** satır (815 belge; yalnız Apache 2.0 / MIT / CC BY 4.0 / CC BY-NC-SA 4.0)
  - `val.jsonl`: **1.371** satır (90 belge) · `test_in.jsonl`: **1.349** satır (90 belge)

## Çalıştırma (Colab CLI L4)
```powershell
# 1) Veriyi (yeniden) hazırla ve denetle
python scripts/ozgun_ve_kor_uret.py
uv run --with datasets --with pyarrow python scripts/hazirla_veri.py
python scripts/denetle_veri.py

# 2) Birim testlerini çalıştır
uv run --with pytest python -m pytest -v

# 3) Colab Pro L4 üzerinde baz ölçüm + Flash eğitimi + kalibrasyon + GGUF (VM otomatik kapanır)
.\colab\calistir_l4.ps1 -TrainMix all_clean -Epochs 3 -Rank 32 -ExportGGUF
```

## Proje Düzeni
- `scripts/`: Veri hazırlama (`hazirla_veri.py`), özgün/kör test üreteci (`ozgun_ve_kor_uret.py`), veri kalite ve sızıntı denetimi (`denetle_veri.py`), yerel `llama-server` canlı GGUF doğrulaması (`dogrula_gguf.py`)
- `training/`: `Mapika/decider-2b` uyumlu paketleme ve soft-label kayıp (`format_decider.py`), L4 `bf16` LoRA eğitimi (`egit_flash.py`), kalibrasyon + simetri ölçümü (`degerlendir.py`), GGUF dönüştürme ve parity kontrolü (`export_gguf.py`)
- `colab/`: `google-colab-cli` uçtan uca L4 orkestrasyonu (`calistir_l4.ps1`), tarayıcı yedek defteri (`notebook_olustur.py`, `megazeka_decision_flash_l4.ipynb`) ve Triton hızlandırmalı Aşama 2–4 koşu betiği (`hizli_asama234.py`)
- `reports/`: Taban (`baz_decider2b.json`), Flash v1 (`flash_v1.json`) ve yerel RTX 4060 GGUF canlı doğrulama (`gguf_verify.json`) raporları
- `src/megazeka_decision/`: Yerel PyTorch çıkarım ve CLI araçları (`karar.py` Flash v1, `karar_pro.py` Pro v1 + `/v1/systemone` istemcisi)
- `eval/`: 100 soruluk kör Türkçe test (`kor_test.jsonl`) ve 36 soruluk simetri testi (`simetri_test.jsonl`)
- `data/ozgun/`: 153 özgün Türkçe karar eğitim örneği (`ozgun_train.jsonl`)
- `docs/`: Derin veri denetim raporu (`VERI_DENETIMI.md`) ve Flash v1 eğitim/değerlendirme raporu (`SONUC_RAPORU_FLASH_V1.md`)
- `tests/`: Lisans, sızıntı, denge ve format birim testleri (`test_veri_ve_format.py`)

## Lisans Politikası
- **Kaynak kodlar:** MIT Lisansı ([`LICENSE`](LICENSE)).
- **Model ağırlıkları ve özgün Türkçe karar verisi / kör test seti:** **CC BY-NC-SA 4.0**.
- **Taban model ve dış veri atıfları:** Bkz. [`NOTICE`](NOTICE).

## Yazar
- **Mustafa Karatüm** — ORCID: [0009-0006-7053-2872](https://orcid.org/0009-0006-7053-2872)
