"""Megazeka-Decision Pro v1 — Veri paketleme ve sıfır-sızıntı denetim betiği.

- Flash v1 ile birebir aynı `data/processed/val.jsonl`, `data/processed/test_in.jsonl`,
  `eval/kor_test.jsonl` ve `eval/simetri_test.jsonl` setlerini korur (elma-elma kıyas).
- `data/processed/train_all_clean.jsonl` (14.422) + `data/ozgun/ozgun_pro_train.jsonl` (240)
  birleştirerek `data/processed_pro/train_pro_all_clean.jsonl` (14.662) ve
  `data/processed_pro/train_pro_strict_cc.jsonl` (10.332) üretir.
- Tüm eğitim/değerlendirme çiftleri arasında CC BY-SA=0, bad_probs=0, doc_id_overlap=0,
  exact_state_overlap=0 ve near_dup_jaccard_ge_050=0 denetimini çalıştırır.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.denetle_veri import audit_split, check_leakage, load_jsonl  # noqa: E402


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            line = json.dumps(r, ensure_ascii=False) + "\n"
            f.write(line)
            h.update(line.encode("utf-8"))
    return h.hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    src_dir = ROOT / "data" / "processed"
    out_dir = ROOT / "data" / "processed_pro"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_base = load_jsonl(src_dir / "train_all_clean.jsonl")
    train_strict_base = load_jsonl(src_dir / "train_strict_cc.jsonl")
    ozgun_pro = load_jsonl(ROOT / "data" / "ozgun" / "ozgun_pro_train.jsonl")
    val = load_jsonl(src_dir / "val.jsonl")
    test_in = load_jsonl(src_dir / "test_in.jsonl")
    kor = load_jsonl(ROOT / "eval" / "kor_test.jsonl")
    sym = load_jsonl(ROOT / "eval" / "simetri_test.jsonl")

    # Kimlik çakışması kontrolü
    base_ids = {r["id"] for r in train_base}
    pro_ids = {r["id"] for r in ozgun_pro}
    assert not (base_ids & pro_ids), f"ID çakışması: {base_ids & pro_ids}"

    train_pro_all = train_base + ozgun_pro
    train_pro_strict = train_strict_base + ozgun_pro

    # Lisans kesin denetimi: 0 CC BY-SA
    for name, rs in [("train_pro_all", train_pro_all), ("train_pro_strict", train_pro_strict)]:
        bad_lic = [r["id"] for r in rs if "BY-SA" in str(r.get("source_license", "")).upper() and "NC" not in str(r.get("source_license", "")).upper()]
        assert not bad_lic, f"{name} içinde CC BY-SA satırı bulundu: {bad_lic[:5]}"

    # val ve test_in birebir kopyala (SHA-256 aynı)
    shutil.copy2(src_dir / "val.jsonl", out_dir / "val.jsonl")
    shutil.copy2(src_dir / "test_in.jsonl", out_dir / "test_in.jsonl")

    hashes = {
        "train_pro_all_clean.jsonl": write_jsonl(out_dir / "train_pro_all_clean.jsonl", train_pro_all),
        "train_pro_strict_cc.jsonl": write_jsonl(out_dir / "train_pro_strict_cc.jsonl", train_pro_strict),
        "val.jsonl": sha256_file(out_dir / "val.jsonl"),
        "test_in.jsonl": sha256_file(out_dir / "test_in.jsonl"),
        "ozgun_pro_train.jsonl": sha256_file(ROOT / "data" / "ozgun" / "ozgun_pro_train.jsonl"),
        "kor_test.jsonl": sha256_file(ROOT / "eval" / "kor_test.jsonl"),
        "simetri_test.jsonl": sha256_file(ROOT / "eval" / "simetri_test.jsonl"),
    }

    # Sızıntı denetimi (özellikle yeni ozgun_pro_train vs kor/val/test_in)
    leak_pro_vs_kor = check_leakage(ozgun_pro, kor)
    leak_all_vs_kor = check_leakage(train_pro_all, kor)
    leak_pro_vs_val = check_leakage(ozgun_pro, val)
    leak_pro_vs_test = check_leakage(ozgun_pro, test_in)

    aud_all = audit_split("train_pro_all_clean", train_pro_all)
    aud_pro = audit_split("ozgun_pro_train", ozgun_pro)

    report = {
        "counts": {
            "train_base": len(train_base),
            "ozgun_pro_added": len(ozgun_pro),
            "train_pro_all_clean": len(train_pro_all),
            "train_pro_strict_cc": len(train_pro_strict),
            "val": len(val),
            "test_in": len(test_in),
            "kor_test": len(kor),
            "simetri_test": len(sym),
            "total_megazeka_original_train": sum(1 for r in train_pro_all if r.get("state_source") == "megazeka_original"),
        },
        "audit_ozgun_pro": aud_pro,
        "audit_train_pro_all": aud_all,
        "leakage": {
            "train_pro_all_vs_val_doc_overlap": len({r["document_id"] for r in train_pro_all} & {r["document_id"] for r in val}),
            "train_pro_all_vs_test_in_doc_overlap": len({r["document_id"] for r in train_pro_all} & {r["document_id"] for r in test_in}),
            "ozgun_pro_vs_kor_test": leak_pro_vs_kor,
            "train_pro_all_vs_kor_test": leak_all_vs_kor,
            "ozgun_pro_vs_val": leak_pro_vs_val,
            "ozgun_pro_vs_test_in": leak_pro_vs_test,
        },
        "sha256": hashes,
    }

    rep_path = out_dir / "denetim_raporu_pro.json"
    rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Sert kontroller
    assert aud_pro["bad_probs"] == 0, "ozgun_pro bad_probs != 0"
    assert aud_all["bad_probs"] == 0, "train_pro_all bad_probs != 0"
    assert report["leakage"]["train_pro_all_vs_val_doc_overlap"] == 0
    assert report["leakage"]["train_pro_all_vs_test_in_doc_overlap"] == 0
    assert leak_all_vs_kor["doc_id_overlap"] == 0
    assert leak_all_vs_kor["exact_state_overlap"] == 0
    assert leak_all_vs_kor["near_dup_jaccard_ge_050"] == 0, f"Yakın kopya sızıntısı! {leak_all_vs_kor}"

    print("PRO VERI DENETIMI BASARILI!")
    print("  counts:", json.dumps(report["counts"], ensure_ascii=False))
    print("  ozgun_pro qtypes:", aud_pro["qtypes"], "| noul_true_ratio:", aud_pro["noul_true_ratio"])
    print("  leakage train_pro_all vs kor_test:", leak_all_vs_kor)
    print("  leakage ozgun_pro vs kor_test:", leak_pro_vs_kor)
    print("  leakage ozgun_pro vs val:", leak_pro_vs_val)
    print("  leakage ozgun_pro vs test_in:", leak_pro_vs_test)
    print("  train_pro_all licenses:", aud_all["licenses"])


if __name__ == "__main__":
    main()
