"""Megazeka-Decision Flash veri hazırlama ve lisans denetim betiği.

- `cisimcik/turkish-decisions-max-19k` setini indirir ve `state_source` lisansına göre denetler.
- CC BY-SA 4.0 kaynaklı `turkish-nlp-suite/ForumSohbetleri` satırlarını KESİN olarak dışlar
  (CC BY-NC-SA 4.0 uyumluluğu gereği).
- `document_id` bazlı, `skill` katmanlı, sızıntısız `train` / `val` / `test_in` bölünmesi üretir.
- İki temiz paket üretir:
    1) `train_all_clean.jsonl`: Apache 2.0 + MIT + CC BY 4.0 + ODC-By 1.0 (CC BY-SA hariç tümü)
    2) `train_strict_cc.jsonl`: Yalnızca Apache 2.0 + MIT + CC BY 4.0 (ODC-By FineWeb hariç)
- Ayrıca `data/ozgun/` altındaki kendi özgün Türkçe karar örneklerimizi (varsa) eğitim paketine ekler.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from datasets import load_dataset

# Kaynak lisans tablosu (cisimcik/turkish-decisions-max-19k README doğrulaması, 2026-12-23)
SOURCE_LICENSES: dict[str, tuple[str, str]] = {
    "generated": ("Apache-2.0", "strict_ok"),
    "PersonalAILab/AFM-WebAgent-SFT-Dataset": ("Apache-2.0", "strict_ok"),
    "isakulaksiz/turkish-fake-news-detection": ("MIT", "strict_ok"),
    "bigcode/commitpackft": ("MIT", "strict_ok"),
    "YvanCarre/Loghub_dataset": ("MIT", "strict_ok"),
    "Ethosoft/Turkish-Recipe-Corpus": ("CC-BY-4.0", "strict_ok"),
    "nebius/SWE-agent-trajectories": ("CC-BY-4.0", "strict_ok"),
    "emreseyhan/Turkish-customer-service-conversations": ("CC-BY-4.0", "strict_ok"),
    "HuggingFaceFW/fineweb-2": ("ODC-By-1.0", "train_only_odc"),
    "HuggingFaceFW/fineweb-edu": ("ODC-By-1.0", "train_only_odc"),
    "turkish-nlp-suite/ForumSohbetleri": ("CC-BY-SA-4.0", "excluded_bysa"),
}


def normalize_row(row: dict[str, Any]) -> dict[str, Any]:
    """Satırı System One + Mapika/decider uyumlu standart kayıt şemasına çevirir."""
    qtype = row["question_type"]
    if qtype not in ("choice", "noul", "score"):
        raise ValueError(f"Bilinmeyen question_type: {qtype}")

    criteria = json.loads(row["criteria"]) if isinstance(row["criteria"], str) else row["criteria"]
    options = list(row["options"])
    probs = [float(p) for p in row["probs"]]

    if len(options) != len(probs):
        raise ValueError(f"options ({len(options)}) != probs ({len(probs)}) id={row.get('id')}")
    total_p = sum(probs)
    if total_p <= 0:
        raise ValueError(f"Sıfır olasılık toplamı id={row.get('id')}")
    probs = [p / total_p for p in probs]

    # KRİTİK KONTROL: cisimcik noul için options=["true", "false"] ve probs[0]=P(true) verir.
    # Mapika/decider systemone.py ise names=[False, True], options=["no: ...", "yes: ..."] kullanır.
    # Standart şemamızda hem ham System One question spec'ini hem de decider sırasına hazır alanları saklıyoruz.
    if qtype == "noul":
        if [str(o).lower() for o in options] == ["true", "false"]:
            p_true, p_false = probs[0], probs[1]
        elif [str(o).lower() for o in options] == ["false", "true"]:
            p_false, p_true = probs[0], probs[1]
        else:
            raise ValueError(f"Beklenmeyen noul options: {options}")
        decider_options = [
            f"no: {criteria['false']}" if isinstance(criteria, dict) and criteria.get("false") else "no",
            f"yes: {criteria['true']}" if isinstance(criteria, dict) and criteria.get("true") else "yes",
        ]
        decider_probs = [p_false, p_true]
        gold_idx = 1 if p_true >= p_false else 0
    elif qtype == "choice":
        if isinstance(criteria, dict):
            decider_options = [
                f"{k}: {criteria[k]}" if criteria.get(k) not in (None, "") else str(k)
                for k in options
            ]
        else:
            decider_options = [str(o) for o in options]
        decider_probs = probs
        gold_idx = max(range(len(decider_probs)), key=decider_probs.__getitem__)
    else:  # score
        if isinstance(criteria, list):
            decider_options = [f"{i}: {c}" for i, c in enumerate(criteria)]
            legend = [str(c) for c in criteria]
        elif isinstance(criteria, dict):
            keys = sorted(criteria.keys(), key=float)
            decider_options = [f"{i}: {criteria[k]}" for i, k in enumerate(keys)]
            legend = [str(criteria[k]) for k in keys]
        else:
            decider_options = [f"{i}: {o}" for i, o in enumerate(options)]
            legend = [str(o) for o in options]
        decider_probs = probs
        gold_idx = max(range(len(decider_probs)), key=decider_probs.__getitem__)

    src = row.get("state_source", "generated")
    lic_name, lic_tier = SOURCE_LICENSES.get(src, ("UNKNOWN", "excluded_unknown"))

    rec = {
        "id": str(row["id"]),
        "document_id": str(row["document_id"]),
        "question_key": str(row.get("question_key", "")),
        "state": row["state"],
        "state_format": row.get("state_format", "text"),
        "question_type": qtype,
        "instructions": str(row["instructions"]),
        "criteria": criteria,
        "decider_options": decider_options,
        "decider_probs": [round(x, 6) for x in decider_probs],
        "gold_idx": int(gold_idx),
        "skill": str(row.get("skill", "general")),
        "language": str(row.get("language", "tr")),
        "lang_mode": str(row.get("lang_mode", "tr/tr")),
        "register": str(row.get("register", "unknown")),
        "difficulty": str(row.get("difficulty", "unknown")),
        "disagreement": float(row.get("disagreement", 0.0) or 0.0),
        "state_source": src,
        "source_license": lic_name,
        "license_tier": lic_tier,
        "origin": "cisimcik/turkish-decisions-max-19k",
    }
    if qtype == "score":
        rec["score_legend"] = legend
    return rec


def split_documents(
    rows: list[dict[str, Any]],
    val_ratio: float = 0.08,
    test_ratio: float = 0.08,
    seed: int = 42,
) -> dict[str, str]:
    """Her `document_id`'yi baskın `skill` sınıfına göre katmanlı olarak train/val/test_in'e atar."""
    doc_skills: dict[str, Counter[str]] = defaultdict(Counter)
    for r in rows:
        doc_skills[r["document_id"]][r["skill"]] += 1

    skill_to_docs: dict[str, list[str]] = defaultdict(list)
    for doc_id, cnt in doc_skills.items():
        primary = cnt.most_common(1)[0][0]
        skill_to_docs[primary].append(doc_id)

    rng = random.Random(seed)
    doc_split: dict[str, str] = {}
    for skill, docs in sorted(skill_to_docs.items()):
        docs.sort()
        rng.shuffle(docs)
        n = len(docs)
        n_test = max(1, round(n * test_ratio)) if n >= 10 else (1 if n >= 5 else 0)
        n_val = max(1, round(n * val_ratio)) if n >= 10 else (1 if n >= 4 else 0)
        for d in docs[:n_test]:
            doc_split[d] = "test_in"
        for d in docs[n_test : n_test + n_val]:
            doc_split[d] = "val"
        for d in docs[n_test + n_val :]:
            doc_split[d] = "train"
    return doc_split


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            line = json.dumps(r, ensure_ascii=False) + "\n"
            f.write(line)
            h.update(line.encode("utf-8"))
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--ozgun-dir", type=Path, default=Path("data/ozgun"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    print("1) Hugging Face'ten `cisimcik/turkish-decisions-max-19k` yükleniyor...")
    ds = load_dataset("cisimcik/turkish-decisions-max-19k", split="train")
    print(f"   Toplam ham satır: {len(ds)}")

    source_counts: Counter[str] = Counter()
    tier_counts: Counter[str] = Counter()
    clean_rows: list[dict[str, Any]] = []
    excluded_rows = 0
    dedup_dropped = 0
    seen_sig: set[str] = set()

    for raw in ds:
        src = raw.get("state_source", "generated")
        source_counts[src] += 1
        rec = normalize_row(raw)
        tier_counts[rec["license_tier"]] += 1
        if rec["license_tier"].startswith("excluded"):
            excluded_rows += 1
            continue
        sig = hashlib.md5(
            (str(rec["state"]).strip() + "||" + rec["instructions"].strip() + "||" + "|".join(rec["decider_options"])).encode("utf-8")
        ).hexdigest()
        if sig in seen_sig:
            dedup_dropped += 1
            continue
        seen_sig.add(sig)
        clean_rows.append(rec)

    print(f"   Lisans denetimi: {len(clean_rows)} temiz satır, {excluded_rows} dışlanan (CC BY-SA), {dedup_dropped} mükerrer elendi.")
    for src, cnt in source_counts.most_common():
        lic, tier = SOURCE_LICENSES.get(src, ("UNKNOWN", "excluded_unknown"))
        print(f"     - {src:50s} | {cnt:5d} | {lic:12s} | {tier}")

    # Belge bazlı sızıntısız bölme
    doc_split = split_documents(clean_rows, val_ratio=0.08, test_ratio=0.08, seed=args.seed)
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test_in": []}
    for r in clean_rows:
        splits[doc_split[r["document_id"]]].append(r)

    # Belge çakışma kontrolü (sıfır sızıntı garantisi)
    tr_docs = {r["document_id"] for r in splits["train"]}
    va_docs = {r["document_id"] for r in splits["val"]}
    te_docs = {r["document_id"] for r in splits["test_in"]}
    assert not (tr_docs & va_docs), "train/val belge çakışması!"
    assert not (tr_docs & te_docs), "train/test_in belge çakışması!"
    assert not (va_docs & te_docs), "val/test_in belge çakışması!"

    # Varsa kendi özgün Türkçe eğitim eklerimizi oku (sadece train'e girer, val/test kirlenmez)
    ozgun_train: list[dict[str, Any]] = []
    ozgun_path = args.ozgun_dir / "ozgun_train.jsonl"
    if ozgun_path.exists():
        with ozgun_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    ozgun_train.append(json.loads(line))
        print(f"   Özgün Türkçe eğitim ekleri yüklendi: {len(ozgun_train)} satır")

    train_all = splits["train"] + ozgun_train
    train_strict = [r for r in splits["train"] if r["license_tier"] == "strict_ok"] + ozgun_train

    hashes = {
        "train_all_clean.jsonl": write_jsonl(args.out_dir / "train_all_clean.jsonl", train_all),
        "train_strict_cc.jsonl": write_jsonl(args.out_dir / "train_strict_cc.jsonl", train_strict),
        "val.jsonl": write_jsonl(args.out_dir / "val.jsonl", splits["val"]),
        "test_in.jsonl": write_jsonl(args.out_dir / "test_in.jsonl", splits["test_in"]),
    }

    # Özet rapor
    def qtype_dist(rs: list[dict[str, Any]]) -> dict[str, int]:
        return dict(Counter(r["question_type"] for r in rs))

    report = {
        "raw_total": len(ds),
        "excluded_total": excluded_rows,
        "clean_total": len(clean_rows),
        "ozgun_train_added": len(ozgun_train),
        "source_counts": dict(source_counts),
        "tier_counts": dict(tier_counts),
        "splits": {
            "train_all_clean": {"rows": len(train_all), "docs": len(tr_docs) + len({r["document_id"] for r in ozgun_train}), "qtypes": qtype_dist(train_all)},
            "train_strict_cc": {"rows": len(train_strict), "qtypes": qtype_dist(train_strict)},
            "val": {"rows": len(splits["val"]), "docs": len(va_docs), "qtypes": qtype_dist(splits["val"])},
            "test_in": {"rows": len(splits["test_in"]), "docs": len(te_docs), "qtypes": qtype_dist(splits["test_in"])},
        },
        "zero_doc_leakage_verified": True,
        "sha256": hashes,
    }
    report_path = args.out_dir / "veri_raporu.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n2) Hazır! Özet:")
    print(json.dumps(report["splits"], ensure_ascii=False, indent=2))
    print(f"   Rapor: {report_path}")


if __name__ == "__main__":
    main()
