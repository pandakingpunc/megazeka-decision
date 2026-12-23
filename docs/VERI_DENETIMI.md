# Veri Denetim Raporu (`megazeka-decision`)

Bu rapor, `megazeka-decision` projesinin işlenmiş eğitim, doğrulama, test, kör test ve simetri testi verilerinin lisans, dağılım, uzunluk, ayrışma ve sızıntı (leakage) denetim sonuçlarını özetler. Tüm sayılar `data/processed/veri_raporu.json`, `data/processed/denetim_raporu.json` ve ilgili JSONL dosyalarından birebir alınmıştır.

## 1. Veri Kaynakları ve Lisans Denetimi

Taban açık karar veri seti olan `cisimcik/turkish-decisions-max-19k` toplam **18.853 ham satır** içerir. Lisans denetimi sonucunda üç katman tanımlanmıştır:

- **`strict_ok` (11.899 ham satır + 153 özgün eğitim satırı):** Apache-2.0, MIT, CC-BY-4.0 ve proje içi CC-BY-NC-SA-4.0 kaynaklar.
- **`train_only_odc` (5.090 ham satır):** ODC-By-1.0 lisanslı `HuggingFaceFW/fineweb-2` ve `HuggingFaceFW/fineweb-edu` kaynakları. Yalnızca eğitim karışımında atıfla kullanılır; projenin CC BY-NC-SA 4.0 özgün veri paketinde **yeniden dağıtılmaz**.
- **`excluded_bysa` (1.864 ham satır):** CC-BY-SA-4.0 lisanslı `turkish-nlp-suite/ForumSohbetleri` alt kümesi. CC BY-SA 4.0'ın ShareAlike koşulu ile eğitilen model/özgün veri seti için hedeflenen **CC BY-NC-SA 4.0** lisansı uyumsuz olduğundan (NC kısıtı çakışması) bu **1.864 satır eğitimden ve tüm işlenmiş/değerlendirme dosyalarından tamamen çıkarılmıştır**.

Çıkarma sonrası kalan temiz havuz: `18.853 - 1.864 = 16.989` satır (`train_all_clean` içindeki `14.269` + `val` `1.371` + `test_in` `1.349`). Buna **153 özgün Türkçe eğitim satırı** (`data/ozgun/ozgun_train.jsonl`) eklenerek `train_all_clean` **14.422** satıra ulaşmıştır.

### Eğitim Seti Ayrımı: `train_all_clean` vs `train_strict_cc`

| Eğitim Dosyası | Satır | Tekil Belge | ODC-By-1.0 (FineWeb) | CC-BY-SA-4.0 | Kapsam |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `train_all_clean.jsonl` | 14.422 | 1.095 | 4.330 | 0 | Tüm temiz kaynaklar (`strict_ok` + atıflı `train_only_odc`) |
| `train_strict_cc.jsonl` | 10.092 | 815 | 0 | 0 | Yalnızca `strict_ok` (FineWeb / ODC-By-1.0 içermez) |

### Ham ve İşlenmiş Kaynak Dağılımı

| Kaynak | Lisans | Katman | Ham Satır | `train_all_clean` | `train_strict_cc` | `val` | `test_in` |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `generated` | Apache-2.0 | `strict_ok` | 9.969 | 8.354 | 8.354 | 688 | 927 |
| `PersonalAILab/AFM-WebAgent-SFT-Dataset` | Apache-2.0 | `strict_ok` | 108 | 51 | 51 | 57 | 0 |
| `Ethosoft/Turkish-Recipe-Corpus` | CC-BY-4.0 | `strict_ok` | 612 | 529 | 529 | 38 | 45 |
| `nebius/SWE-agent-trajectories` | CC-BY-4.0 | `strict_ok` | 419 | 368 | 368 | 51 | 0 |
| `emreseyhan/Turkish-customer-service-conversations` | CC-BY-4.0 | `strict_ok` | 281 | 225 | 225 | 18 | 38 |
| `isakulaksiz/turkish-fake-news-detection` | MIT | `strict_ok` | 247 | 204 | 204 | 21 | 22 |
| `bigcode/commitpackft` | MIT | `strict_ok` | 166 | 128 | 128 | 38 | 0 |
| `YvanCarre/Loghub_dataset` | MIT | `strict_ok` | 97 | 80 | 80 | 17 | 0 |
| `HuggingFaceFW/fineweb-2` | ODC-By-1.0 | `train_only_odc` | 4.261 | 3.717 | 0 | 334 | 210 |
| `HuggingFaceFW/fineweb-edu` | ODC-By-1.0 | `train_only_odc` | 829 | 613 | 0 | 109 | 107 |
| `turkish-nlp-suite/ForumSohbetleri` | CC-BY-SA-4.0 | `excluded_bysa` | 1.864 | 0 | 0 | 0 | 0 |
| `megazeka_original` (`ozgun_train.jsonl`) | CC-BY-NC-SA-4.0 | `strict_ok` | — | 153 | 153 | 0 | 0 |
| **Toplam** | — | — | **18.853** | **14.422** | **10.092** | **1.371** | **1.349** |

> `NOTICE` dosyasındaki lisans kurallarına göre `ODC-By-1.0` satırları (`fineweb-2` ve `fineweb-edu`) sadece eğitim karışımında atıfla kullanılır ve CC BY-NC-SA 4.0 veri paketinde yeniden dağıtılmaz. `CC-BY-SA-4.0` (`ForumSohbetleri`) satırları hiçbir splitte bulunmaz.

### İşlenmiş Dosya SHA-256 Özetleri (`veri_raporu.json`)

| Dosya | SHA-256 |
| :--- | :--- |
| `train_all_clean.jsonl` | `fe49d43f3e9322fdbc7965d3266aafb17b8705091a995307003eb1869650e679` |
| `train_strict_cc.jsonl` | `02a370df879ecd88db585eb75a513b643da01eb5566971e40a497b8651ec4874` |
| `val.jsonl` | `1d898ead1245bfab5eed0f362688d54f4bd95829f577c07133b825578304903b` |
| `test_in.jsonl` | `ee65cae7d6ea7123c9d198f81b47edfc3097ce7630ec003e5923fd646b363d78` |

## 2. Split Dağılımları ve Soru Tipleri

| Split | Satır | Tekil Belge | `choice` | `noul` | `score` | `noul_true_ratio` | Seçenek Min–Max | `opt > 10` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `train_all_clean` | 14.422 | 1.095 | 5.672 | 5.521 | 3.229 | 0,5244 | 2–231 | 763 |
| `train_strict_cc` | 10.092 | 815 | 3.954 | 3.984 | 2.154 | 0,5053 | 2–231 | 485 |
| `val` | 1.371 | 90 | 545 | 528 | 298 | 0,5379 | 2–155 | 82 |
| `test_in` | 1.349 | 90 | 533 | 538 | 278 | 0,5242 | 2–230 | 68 |
| `kor_test` | 100 | 96 | 36 | 43 | 21 | 0,5116 | 2–5 | 0 |
| `simetri_test` | 36 | 36 | 36 | 0 | 0 | 0,0000 | 3–4 | 0 |

Tüm splitlerde `noul` evet/hayır dengesi `0,50–0,54` bandındadır. `choice` sorularında `gold_idx` dağılımı (ilk 6 konum):

| Split | `0` | `1` | `2` | `3` | `4` | `5` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `train_all_clean` | 1.273 | 1.192 | 1.076 | 768 | 451 | 272 |
| `train_strict_cc` | 867 | 850 | 759 | 558 | 316 | 180 |
| `val` | 104 | 113 | 101 | 84 | 41 | 23 |
| `test_in` | 113 | 130 | 95 | 79 | 38 | 17 |
| `kor_test` | 5 | 13 | 10 | 8 | 0 | 0 |
| `simetri_test` | 13 | 6 | 13 | 4 | 0 | 0 |

## 3. Dil Modları (Dahili İngilizce Replay Dahil)

Eğitim ve doğrulama setleri Türkçe ağırlıklı olmakla birlikte, temel `Mapika/decider-2b` yeteneklerini korumak için dahili İngilizce (`en/en`) replay ve çeviri/çapraz dil modları içerir:

| Dil Modu | `train_all_clean` | `train_strict_cc` | `val` | `test_in` | `kor_test` | `simetri_test` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `tr/tr` | 10.881 | 7.629 | 865 | 1.064 | 100 | 36 |
| `en/en` (replay) | 1.274 | 1.002 | 244 | 137 | 0 | 0 |
| `en>tr/tr` | 695 | 354 | 58 | 104 | 0 | 0 |
| `en/tr` | 612 | 612 | 52 | 22 | 0 | 0 |
| `tr>en/tr` | 332 | 100 | 56 | 0 | 0 | 0 |
| `mixed` | 293 | 224 | 66 | 0 | 0 | 0 |
| `xx>tr/tr` | 170 | 62 | 0 | 0 | 0 | 0 |
| `tr/en` | 135 | 109 | 19 | 22 | 0 | 0 |
| `az/tr` | 16 | 0 | 0 | 0 | 0 | 0 |
| `ar/tr` | 14 | 0 | 11 | 0 | 0 | 0 |

`train_all_clean` içinde `en/en` replay oranı yaklaşık `%8,8` (`1.274 / 14.422`), `train_strict_cc` içinde `%9,9` (`1.002 / 10.092`) düzeyindedir.

## 4. Uzunluk, Kalite ve Ayrışma (Disagreement) Bulguları

| Split | `state` karakter p50 / p90 / p99 / max | `> 8.000` | `> 16.000` | `bad_probs` | `empty_states` | `dup_state_q` | `dis ≥ 0,25` | `dis ≥ 0,40` | Ort. `max_prob` | Ort. Norm. Entropi |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `train_all_clean` | 2.205 / 4.729 / 9.243 / 19.586 | 316 | 16 | 0 | 0 | 1 | 1.172 | 776 | 0,8638 | 0,3379 |
| `train_strict_cc` | 2.500 / 5.288 / 9.406 / 19.586 | 316 | 16 | 0 | 0 | 0 | 791 | 527 | 0,8682 | 0,3333 |
| `val` | 2.075 / 5.932 / 8.073 / 8.073 | 19 | 0 | 0 | 0 | 0 | 109 | 73 | 0,8725 | 0,3195 |
| `test_in` | 2.175 / 5.283 / 14.792 / 14.792 | 82 | 0 | 0 | 0 | 0 | 106 | 77 | 0,8674 | 0,3467 |
| `kor_test` | 135 / 204 / 394 / 394 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0,9405 | 0,1963 |
| `simetri_test` | 130 / 236 / 275 / 275 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0,9631 | 0,1457 |

Öne çıkan bulgular:

- Tüm splitlerde **bozuk olasılık (`bad_probs`) = 0** ve **boş belge (`empty_states`) = 0**.
- `train_all_clean` içinde 1 adet mükerrer `(state, question)` çifti tespit edilmiştir (`train_strict_cc`, `val`, `test_in`, `kor_test` ve `simetri_test` içinde 0).
- Eğitim setinde `disagreement ≥ 0,25` olan **1.172** satır (`≥ 0,40`: **776** satır) vardır. `training/format_decider.py` içindeki `record_to_questions`, bu satırların kayıp ağırlığını `max(0.6, 1.0 - disagreement)` ile yumuşatır.
- `train_all_clean` ve `train_strict_cc` içinde 8.000 karakter üstü **316**, 16.000 karakter üstü **16** belge bulunur (`encode_pack` varsayılan `max_ctx_tokens=2048` sınırı uygular).
- Çok seçenekli sorular (`opt > 10`) eğitimde **763** (`train_strict_cc`: **485**), `val` içinde **82**, `test_in` içinde **68** adettir; `MAX_OPTIONS=255` sınırı içindedir.

## 5. Sızıntı (Leakage) Denetim Sonuçları

`scripts/denetle_veri.py` tarafından yapılan belge kimliği, tam metin ve 5-gram karakter Jaccard benzerliği kontrollerinin tamamı sıfır sızıntı göstermiştir:

| Karşılaştırma | `doc_id_overlap` | `exact_state_overlap` | `near_dup_jaccard_ge_050` | `max_jaccard_similarity` |
| :--- | ---: | ---: | ---: | ---: |
| `train_all_clean` vs `val` | 0 | — | — | — |
| `train_all_clean` vs `test_in` | 0 | — | — | — |
| `val` vs `test_in` | 0 | — | — | — |
| `train_all_clean` vs `kor_test` | 0 | 0 | 0 | **0,1250** |
| `val` vs `kor_test` | 0 | 0 | 0 | **0,0345** |

`veri_raporu.json` içindeki `zero_doc_leakage_verified` bayrağı `true` olarak doğrulanmıştır.

## 6. Özgün Türkçe Ekler, Kör Test ve Simetri Testi

İlk denetimde eksik/zayıf kalan Türkçe beceri alanlarını (pragmatik, araç çağırma, duygu/risk puanlama, güvenlik, yönlendirme vb.) güçlendirmek için üç özgün `CC-BY-NC-SA-4.0` set üretilmiştir:

### `data/ozgun/ozgun_train.jsonl` — 153 Özgün Türkçe Eğitim Satırı

- **Toplam:** 153 satır, 147 tekil belge, tamamı `tr/tr`, `register: natural`, `CC-BY-NC-SA-4.0`, `strict_ok`.
- **Soru tipi dağılımı:** `choice`: 57, `score`: 49, `noul`: 47.
- **Beceri (`skill`) dağılımı:** `pragmatics` (27), `tool_calling` (18), `sentiment_score` (15), `security` (14), `risk_score` (12), `routing` (12), `nli` (12), `summarization` (8), `translation` (8), `assistant_judge` (6), `grammar` (6), `problem_solving` (5), `reading_qa` (4), `instruction_following` (4), `coding` (1), `odd_inputs` (1).
- Bu 153 satır hem `train_all_clean.jsonl` hem de `train_strict_cc.jsonl` içine dahil edilmiştir.

### `eval/kor_test.jsonl` — 100 Soruluk Dengeli Kör Test

- **Toplam:** 100 satır, 96 tekil belge, tamamı `tr/tr`, `CC-BY-NC-SA-4.0`, `strict_ok`.
- **Soru tipi dağılımı:** `choice`: 36, `noul`: 43 (`noul_true_ratio`: 0,5116 — 22 `true`, 21 `false`), `score`: 21.
- **`choice` doğru cevap konumları (`gold_idx`):** `0`: 5, `1`: 13, `2`: 10, `3`: 8 (4 farklı pozisyon).
- **Üslup dağılımı (`registers`):** `natural`: 92, `asr`: 4, `no_diacritics`: 2, `colloquial`: 2.
- **Başlıca beceriler:** `routing` (10), `reading_qa` (9), `nli` (9), `pragmatics` (8), `tool_calling` (8), `coding` (7), `sentiment_score` (5), `documents` (5), `instruction_following` (5), `translation` (4), `grammar` (4), `security` (4), `problem_solving` (4).

### `eval/simetri_test.jsonl` — 36 Soruluk Seçenek Sırası Simetri Testi

- **Toplam:** 36 satır, 36 tekil belge, tamamı `choice`, `tr/tr`, `CC-BY-NC-SA-4.0`, `strict_ok`.
- `eval/kor_test.jsonl` içindeki **36 `choice` sorusunun tamamının** `_rev` sonekli ters seçenek ve ters olasılık sıralı kopyasıdır (konum yanlılığı / order-invariance ölçümü için).
- **`gold_idx` dağılımı:** `0`: 13, `1`: 6, `2`: 13, `3`: 4 (orijinal `kor_test` `choice` dağılımının ayna görüntüsü).
