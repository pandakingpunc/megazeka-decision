"""Megazeka-Decision veri kalite denetim betiği.

İncelenenler:
- Lisans katmanları ve yasaklı kaynak kontrolü (CC BY-SA 4.0 = 0 satır garantisi)
- Belge/satır tekilliği, mükerrer state/soru tespiti
- Olasılık geçerliliği (NaN, negatif, toplam != 1, aşırı ayrışma / high disagreement)
- Soru tipleri, seçenek sayıları, konum yanlılığı (gold_idx dağılımı), Noul evet/hayır dengesi
- Belge uzunluk dağılımı (karakter / yaklaşık token) ve çok uzun belgeler
- Dil/üslup/zorluk dağılımı
- Kör test (`eval/kor_test.jsonl`) ile eğitim setleri arasında tam & n-gram sızıntı kontrolü
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def char_ngrams(s: str, n: int = 5) -> set[str]:
    t = norm_text(s)
    if len(t) < n:
        return {t}
    return {t[i : i + n] for i in range(0, len(t) - n + 1, 2)}


def audit_split(name: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    qtypes = Counter(r["question_type"] for r in rows)
    skills = Counter(r["skill"] for r in rows)
    lang_modes = Counter(r.get("lang_mode", "?") for r in rows)
    registers = Counter(r.get("register", "?") for r in rows)
    difficulties = Counter(r.get("difficulty", "?") for r in rows)
    licenses = Counter(r.get("source_license", "?") for r in rows)
    tiers = Counter(r.get("license_tier", "?") for r in rows)
    sources = Counter(r.get("state_source", "?") for r in rows)

    opt_lens = Counter()
    gold_pos = Counter()
    noul_true = 0
    noul_total = 0
    bad_probs = 0
    empty_states = 0
    high_disagree = 0
    very_high_disagree = 0
    state_lens = []
    seen_pairs = set()
    dup_pairs = 0
    max_probs = []
    entropies = []

    for r in rows:
        st = r["state"]
        if not isinstance(st, str) or not st.strip():
            empty_states += 1
        state_lens.append(len(st) if isinstance(st, str) else 0)

        opts = r["decider_options"]
        probs = r["decider_probs"]
        opt_lens[len(opts)] += 1
        if len(opts) != len(probs) or len(opts) < 2 or len(opts) > 255:
            bad_probs += 1
        elif any((not math.isfinite(p)) or p < -1e-6 or p > 1.0001 for p in probs) or abs(sum(probs) - 1.0) > 1e-3:
            bad_probs += 1

        if r["question_type"] == "noul":
            noul_total += 1
            if probs[1] >= 0.5:
                noul_true += 1
        elif r["question_type"] == "choice":
            gold_pos[r["gold_idx"]] += 1

        dis = float(r.get("disagreement", 0.0) or 0.0)
        if dis >= 0.25:
            high_disagree += 1
        if dis >= 0.40:
            very_high_disagree += 1

        mp = max(probs)
        max_probs.append(mp)
        ent = -sum(p * math.log(p) for p in probs if p > 1e-12)
        entropies.append(ent / math.log(len(probs)) if len(probs) > 1 else 0.0)

        key = hashlib.md5((norm_text(str(st)) + "||" + norm_text(r["instructions"])).encode()).hexdigest()
        if key in seen_pairs:
            dup_pairs += 1
        seen_pairs.add(key)

    state_lens.sort()
    n = len(rows) or 1

    def pct(arr: list[int], q: float) -> int:
        if not arr:
            return 0
        idx = min(len(arr) - 1, int(len(arr) * q))
        return arr[idx]

    return {
        "name": name,
        "rows": len(rows),
        "unique_docs": len({r["document_id"] for r in rows}),
        "qtypes": dict(qtypes),
        "licenses": dict(licenses),
        "tiers": dict(tiers),
        "sources": dict(sources),
        "top_skills": skills.most_common(20),
        "lang_modes": dict(lang_modes),
        "registers": dict(registers),
        "difficulties": dict(difficulties),
        "noul_true_ratio": round(noul_true / max(1, noul_total), 4),
        "choice_gold_pos_top6": dict(gold_pos.most_common(6)),
        "opt_count_min_max": [min(opt_lens) if opt_lens else 0, max(opt_lens) if opt_lens else 0],
        "opt_gt_10": sum(v for k, v in opt_lens.items() if k > 10),
        "bad_probs": bad_probs,
        "empty_states": empty_states,
        "dup_state_question_pairs": dup_pairs,
        "high_disagreement_ge_025": high_disagree,
        "very_high_disagreement_ge_040": very_high_disagree,
        "mean_max_prob": round(sum(max_probs) / n, 4),
        "mean_norm_entropy": round(sum(entropies) / n, 4),
        "state_chars_p50_p90_p99_max": [pct(state_lens, 0.50), pct(state_lens, 0.90), pct(state_lens, 0.99), state_lens[-1] if state_lens else 0],
        "states_gt_8000_chars": sum(1 for x in state_lens if x > 8000),
        "states_gt_16000_chars": sum(1 for x in state_lens if x > 16000),
    }


def check_leakage(train_rows: list[dict[str, Any]], eval_rows: list[dict[str, Any]]) -> dict[str, Any]:
    train_doc_ids = {r["document_id"] for r in train_rows}
    eval_doc_ids = {r["document_id"] for r in eval_rows}
    doc_overlap = len(train_doc_ids & eval_doc_ids)

    train_states = {norm_text(str(r["state"])) for r in train_rows}
    exact_state_overlap = sum(1 for r in eval_rows if norm_text(str(r["state"])) in train_states)

    # N-gram Jaccard taraması (kısa/orta metinlerde gizli kopya var mı?)
    train_grams = [char_ngrams(str(r["state"])) for r in train_rows]
    max_jacc = 0.0
    near_dups = 0
    for r in eval_rows:
        eg = char_ngrams(str(r["state"]))
        best = 0.0
        for tg in train_grams:
            inter = len(eg & tg)
            if inter == 0:
                continue
            j = inter / (len(eg) + len(tg) - inter)
            if j > best:
                best = j
        if best > max_jacc:
            max_jacc = best
        if best >= 0.50:
            near_dups += 1

    return {
        "doc_id_overlap": doc_overlap,
        "exact_state_overlap": exact_state_overlap,
        "near_dup_jaccard_ge_050": near_dups,
        "max_jaccard_similarity": round(max_jacc, 4),
    }


def main() -> None:
    base = Path("data/processed")
    train_all = load_jsonl(base / "train_all_clean.jsonl")
    train_strict = load_jsonl(base / "train_strict_cc.jsonl")
    val = load_jsonl(base / "val.jsonl")
    test_in = load_jsonl(base / "test_in.jsonl")
    kor = load_jsonl(Path("eval/kor_test.jsonl"))
    sym = load_jsonl(Path("eval/simetri_test.jsonl"))

    report = {
        "splits": {
            "train_all_clean": audit_split("train_all_clean", train_all),
            "train_strict_cc": audit_split("train_strict_cc", train_strict),
            "val": audit_split("val", val),
            "test_in": audit_split("test_in", test_in),
            "kor_test": audit_split("kor_test", kor),
            "simetri_test": audit_split("simetri_test", sym),
        },
        "leakage": {
            "train_vs_val_doc_overlap": len({r["document_id"] for r in train_all} & {r["document_id"] for r in val}),
            "train_vs_test_in_doc_overlap": len({r["document_id"] for r in train_all} & {r["document_id"] for r in test_in}),
            "val_vs_test_in_doc_overlap": len({r["document_id"] for r in val} & {r["document_id"] for r in test_in}),
            "train_vs_kor_test": check_leakage(train_all, kor),
            "val_vs_kor_test": check_leakage(val, kor),
        },
    }

    out = base / "denetim_raporu.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
