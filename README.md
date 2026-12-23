# Megazeka-Decision (Türkçe Karar Modelleri — Flash & Pro)

**Megazeka-Decision**, metin üretmek yerine tek bir ileri geçişte (*single forward pass*) bir **durum/bağlam** (`state`) ile **tipli soruları** (`choice`, `noul` evet/hayır, `score` sıralı puanlama) okuyup her seçenek için **kalibre edilmiş olasılık dağılımı** döndüren Türkçe karar modelleri ailesidir.

## Aile Planı
- **Megazeka-Decision Flash** *(v1 hazırlık tamamlandı — eğitim Colab Pro L4'te)*:
  - **Taban model:** [`Mapika/decider-2b`](https://huggingface.co/Mapika/decider-2b) (`Qwen/Qwen3.5-2B-Base`, 1,88B, Apache 2.0, saf `Qwen3_5ForCausalLM` ağırlığı, GGUF uyumlu).
  - **Eğitim:** Colab Pro L4 (`bf16`), PEFT LoRA (`r=32`, `alpha=64`), Soft Cross-Entropy + Brier kalibrasyon kaybı, her epoch taze seçenek permütasyonu (simetri eğitimi), yalnız `val` üzerinde tür bazlı sıcaklık kalibrasyonu (`choice` / `noul` / `score`), `F16` / `Q8_0` / `Q4_K_M` GGUF ihracı.
- **Megazeka-Decision Pro** *(sonraki aşama)*: Daha büyük Apache 2.0 karar tabanı (`4B–12B+`) ile yüksek doğruluklu Türkçe karar modeli.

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
- `scripts/`: Veri hazırlama (`hazirla_veri.py`), özgün/kör test üreteci (`ozgun_ve_kor_uret.py`), veri kalite ve sızıntı denetimi (`denetle_veri.py`)
- `training/`: `Mapika/decider-2b` uyumlu paketleme ve soft-label kayıp (`format_decider.py`), L4 `bf16` LoRA eğitimi (`egit_flash.py`), kalibrasyon + simetri ölçümü (`degerlendir.py`), GGUF dönüştürme ve parity kontrolü (`export_gguf.py`)
- `colab/`: `google-colab-cli` uçtan uca L4 orkestrasyonu (`calistir_l4.ps1`)
- `src/megazeka_decision/`: Yerel PyTorch çıkarım ve CLI aracı (`karar.py`)
- `eval/`: 100 soruluk kör Türkçe test (`kor_test.jsonl`) ve 36 soruluk simetri testi (`simetri_test.jsonl`)
- `data/ozgun/`: 153 özgün Türkçe karar eğitim örneği (`ozgun_train.jsonl`)
- `docs/`: Derin veri denetim raporu (`VERI_DENETIMI.md`)
- `tests/`: Lisans, sızıntı, denge ve format birim testleri (`test_veri_ve_format.py`)

## Lisans Politikası
- **Kaynak kodlar:** MIT Lisansı ([`LICENSE`](LICENSE)).
- **Model ağırlıkları ve özgün Türkçe karar verisi / kör test seti:** **CC BY-NC-SA 4.0**.
- **Taban model ve dış veri atıfları:** Bkz. [`NOTICE`](NOTICE).

## Yazar
- **Mustafa Karatüm** — ORCID: [0009-0006-7053-2872](https://orcid.org/0009-0006-7053-2872)
