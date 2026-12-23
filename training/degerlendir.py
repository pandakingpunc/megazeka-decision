#!/usr/bin/env python3
"""Megazeka-Decision — Değerlendirme, sıcaklık kalibrasyonu ve simetri denetim betiği.

Özellikler:
- Baz `Mapika/decider-2b` veya fine-tune edilmiş Flash modelini (`--model` + opsiyonel `--lora`) ölçer.
- `--val`, `--test-in`, `--kor`, `--simetri` veri setlerinden verilenleri değerlendirir.
- `score` soruları için `--score-mode isolated|list` desteği:
  * `isolated` (varsayılan): Mapika/decider-2b `combine_isolated` formülüyle birebir aynı —
    her düzeyin `P(yes)` olasılığını toplayıp normalize eder.
- Metrikler (genel + `choice`/`noul`/`score` + `skill` bazlı):
  * Accuracy, Soft NLL, Hard NLL, Brier Score, 10-bin ECE, TVD.
- Simetri değerlendirmesi (`--simetri` ile `--kor` eşleştirilerek):
  * `symmetry_choice_match` ve `symmetry_mean_l1`.
- `--fit-temp`: YALNIZCA `--val` ham logit'leri üzerinde grid search (0.05..10.0) ile
  `temperature_by_type` ve genel `temperature` bulur (asla `test_in` veya `kor_test`'e bakmaz!).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from format_decider import (  # noqa: E402
    PackedQuestion,
    encode_pack,
    letter_ids,
    record_to_questions,
    render_state,
)

EPS = 1e-12


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            s = line.strip()
            if not s:
                continue
            try:
                rows.append(json.loads(s))
            except json.JSONDecodeError as exc:
                raise ValueError(f"JSONL parse hatası: {path}:{line_no}: {exc}") from exc
    return rows


def softmax_np(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    t = max(float(temp), 1e-6)
    z = logits.astype(np.float64) / t
    z = z - np.max(z)
    ex = np.exp(z)
    s = np.sum(ex)
    if s <= 0.0 or not np.isfinite(s):
        return np.full_like(z, 1.0 / len(z), dtype=np.float64)
    return ex / s


def combine_isolated(level_logits_no_yes: np.ndarray, temp: float = 1.0) -> np.ndarray:
    """Mapika/decider-2b `combine_isolated` formülü: her düzeyin P(yes) değerini toplayıp normalize eder.

    Args:
        level_logits_no_yes: shape [L, 2], sütun 0 = logit(no), sütun 1 = logit(yes)
        temp: sıcaklık katsayısı
    Returns:
        shape [L] normalize olasılık dağılımı
    """
    t = max(float(temp), 1e-6)
    # P(yes_j) = softmax([logit_no_j / T, logit_yes_j / T])[1] = sigmoid((logit_yes_j - logit_no_j) / T)
    diff = (level_logits_no_yes[:, 1].astype(np.float64) - level_logits_no_yes[:, 0].astype(np.float64)) / t
    # Numerik kararlı sigmoid
    p_yes = np.where(
        diff >= 0.0,
        1.0 / (1.0 + np.exp(-np.clip(diff, -60.0, 60.0))),
        np.exp(np.clip(diff, -60.0, 60.0)) / (1.0 + np.exp(np.clip(diff, -60.0, 60.0))),
    )
    total = float(np.sum(p_yes))
    if total <= 0.0 or not np.isfinite(total):
        return np.full((len(p_yes),), 1.0 / max(1, len(p_yes)), dtype=np.float64)
    return p_yes / total


def record_probs_from_raw(raw_item: dict[str, Any], temp: float) -> np.ndarray:
    """Ham logit kaydından belirli bir sıcaklıkta olasılık dağılımı üretir."""
    if raw_item["is_isolated_score"]:
        return combine_isolated(raw_item["raw_logits"], temp=temp)
    return softmax_np(raw_item["raw_logits"], temp=temp)


@torch.no_grad()
def collect_raw_logits(
    model: Any,
    tok: Any,
    rows: list[dict[str, Any]],
    score_mode: str,
    max_ctx_tokens: int,
    max_options: int,
    eval_batch_tokens: int,
    device: torch.device,
) -> list[dict[str, Any]]:
    """Her karar kaydı için ham logit'leri (sıcaklık uygulanmamış) toplar.

    Not: Her soru bağımsız tek-soru bağlamıyla (`len(questions) == 1`) değerlendirilir;
    bu hem `isolated_levels=True` semantiğiyle hem de `kor`/`simetri` birebir prompt eşliğiyle tam uyumludur.
    """
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    l_ids_all = letter_ids(tok)

    # Tekil eval öğelerini oluştur
    eval_units: list[dict[str, Any]] = []
    for rec_idx, rec in enumerate(rows):
        state_str = render_state(rec["state"], rec.get("state_format", "text"))
        pqs: list[PackedQuestion] = record_to_questions(rec, score_mode=score_mode, rng=None)
        is_iso = rec["question_type"] == "score" and score_mode == "isolated"
        for sub_idx, pq in enumerate(pqs):
            enc = encode_pack(
                state_str=state_str,
                questions=[pq],
                tok=tok,
                rng=None,
                max_ctx_tokens=max_ctx_tokens,
                max_options=max_options,
            )
            eval_units.append(
                {
                    "rec_idx": rec_idx,
                    "sub_idx": sub_idx,
                    "is_iso": is_iso,
                    "ids": enc["ids"],
                    "slot": enc["slots"][0],
                    "nopt": enc["nopts"][0],
                }
            )

    # Uzunluğa göre sıralayıp token bütçesiyle batch'le (padding israfını en aza indir)
    order = sorted(range(len(eval_units)), key=lambda i: len(eval_units[i]["ids"]))
    batches: list[list[int]] = []
    cur: list[int] = []
    cur_max = 0
    for u_idx in order:
        ulen = len(eval_units[u_idx]["ids"])
        next_max = max(cur_max, ulen)
        if cur and next_max * (len(cur) + 1) > eval_batch_tokens:
            batches.append(cur)
            cur = [u_idx]
            cur_max = ulen
        else:
            cur.append(u_idx)
            cur_max = next_max
    if cur:
        batches.append(cur)

    unit_logits: list[np.ndarray | None] = [None] * len(eval_units)

    model.eval()
    for b_indices in batches:
        bsz = len(b_indices)
        max_len = max(len(eval_units[i]["ids"]) for i in b_indices)
        max_k = max(eval_units[i]["nopt"] for i in b_indices)

        input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        slots: list[int] = []
        for bi, u_idx in enumerate(b_indices):
            ids = eval_units[u_idx]["ids"]
            input_ids[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            attention_mask[bi, : len(ids)] = 1
            slots.append(eval_units[u_idx]["slot"])

        input_ids = input_ids.to(device, non_blocking=True)
        attention_mask = attention_mask.to(device, non_blocking=True)
        b_idx_t = torch.arange(bsz, dtype=torch.long, device=device)
        s_idx_t = torch.tensor(slots, dtype=torch.long, device=device)
        l_ids_t = torch.tensor(l_ids_all[:max_k], dtype=torch.long, device=device)

        base_lm = model.get_base_model() if hasattr(model, "get_base_model") else model
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            if hasattr(base_lm, "model") and hasattr(base_lm, "lm_head"):
                h = base_lm.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
                hs = h[b_idx_t, s_idx_t]
                slot_logits = base_lm.lm_head(hs).index_select(-1, l_ids_t)
                softcap = getattr(base_lm.config, "final_logit_softcapping", None)
                if softcap:
                    slot_logits = torch.tanh(slot_logits / float(softcap)) * float(softcap)
            else:
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
                slot_logits = outputs.logits[b_idx_t, s_idx_t].index_select(-1, l_ids_t)

        slot_np = slot_logits.float().cpu().numpy()
        for bi, u_idx in enumerate(b_indices):
            k = eval_units[u_idx]["nopt"]
            unit_logits[u_idx] = slot_np[bi, :k].copy()

    # Birimleri ana kayıtlara geri topla
    grouped: dict[int, list[tuple[int, np.ndarray]]] = defaultdict(list)
    is_iso_by_rec: dict[int, bool] = {}
    for u_idx, unit in enumerate(eval_units):
        r_idx = unit["rec_idx"]
        logits_arr = unit_logits[u_idx]
        assert logits_arr is not None
        grouped[r_idx].append((unit["sub_idx"], logits_arr))
        is_iso_by_rec[r_idx] = unit["is_iso"]

    results: list[dict[str, Any]] = []
    for rec_idx, rec in enumerate(rows):
        pieces = sorted(grouped[rec_idx], key=lambda x: x[0])
        is_iso = is_iso_by_rec[rec_idx]
        if is_iso:
            raw_logits = np.stack([p[1] for p in pieces], axis=0)  # [L, 2]
        else:
            raw_logits = pieces[0][1]  # [K]

        target = np.asarray(rec["decider_probs"], dtype=np.float64)
        # Seçenek kırpması (max_options) olursa hedef olasılık boyutuyla eşleştir
        k_eval = raw_logits.shape[0]
        if len(target) != k_eval:
            target = target[:k_eval]
        t_sum = float(np.sum(target))
        target = (target / t_sum) if t_sum > 0 else np.full((k_eval,), 1.0 / k_eval, dtype=np.float64)
        gold_idx = int(rec.get("gold_idx", int(np.argmax(target))))
        if gold_idx >= k_eval:
            gold_idx = int(np.argmax(target))

        results.append(
            {
                "id": str(rec.get("id", "")),
                "document_id": str(rec.get("document_id", "")),
                "question_type": str(rec.get("question_type", "unknown")),
                "skill": str(rec.get("skill", "unknown")),
                "note": str(rec.get("note", "")),
                "options": list(rec.get("decider_options", [])),
                "target_probs": target,
                "gold_idx": gold_idx,
                "is_isolated_score": is_iso,
                "raw_logits": raw_logits,
            }
        )
    return results


def compute_bucket_metrics(items: list[dict[str, Any]], probs_list: list[np.ndarray]) -> dict[str, Any]:
    """Bir alt küme için Accuracy, Soft NLL, Hard NLL, Brier, 10-bin ECE ve TVD hesaplar."""
    n = len(items)
    if n == 0:
        return {
            "count": 0,
            "accuracy": None,
            "soft_nll": None,
            "hard_nll": None,
            "brier": None,
            "ece": None,
            "tvd": None,
        }

    corrects = np.zeros(n, dtype=np.float64)
    confs = np.zeros(n, dtype=np.float64)
    soft_nlls = np.zeros(n, dtype=np.float64)
    hard_nlls = np.zeros(n, dtype=np.float64)
    briers = np.zeros(n, dtype=np.float64)
    tvds = np.zeros(n, dtype=np.float64)

    for i, (item, p) in enumerate(zip(items, probs_list)):
        t = item["target_probs"]
        gold = item["gold_idx"]
        p_clip = np.clip(p, EPS, 1.0)

        pred = int(np.argmax(p))
        corrects[i] = 1.0 if pred == gold else 0.0
        confs[i] = float(np.max(p))
        soft_nlls[i] = float(-np.sum(t * np.log(p_clip)))
        hard_nlls[i] = float(-math.log(float(p_clip[gold])))
        briers[i] = float(np.sum((p - t) ** 2))
        tvds[i] = float(0.5 * np.sum(np.abs(p - t)))

    # 10-bin Expected Calibration Error
    ece = 0.0
    n_bins = 10
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        if b == n_bins - 1:
            mask = (confs >= lo) & (confs <= hi)
        else:
            mask = (confs >= lo) & (confs < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            avg_acc = float(np.mean(corrects[mask]))
            avg_conf = float(np.mean(confs[mask]))
            ece += (cnt / n) * abs(avg_acc - avg_conf)

    return {
        "count": n,
        "accuracy": round(float(np.mean(corrects)), 6),
        "soft_nll": round(float(np.mean(soft_nlls)), 6),
        "hard_nll": round(float(np.mean(hard_nlls)), 6),
        "brier": round(float(np.mean(briers)), 6),
        "ece": round(float(ece), 6),
        "tvd": round(float(np.mean(tvds)), 6),
    }


def score_dataset(
    raw_items: list[dict[str, Any]],
    temp_by_type: dict[str, float] | None = None,
    default_temp: float = 1.0,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Genel, question_type bazlı ve skill bazlı metrikleri üretir; id -> probs haritası döndürür."""
    probs_all: list[np.ndarray] = []
    probs_by_id: dict[str, np.ndarray] = {}

    for item in raw_items:
        qtype = item["question_type"]
        t_val = float(temp_by_type.get(qtype, default_temp)) if temp_by_type else float(default_temp)
        p = record_probs_from_raw(item, temp=t_val)
        probs_all.append(p)
        probs_by_id[item["id"]] = p

    by_type_items: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_type_probs: dict[str, list[np.ndarray]] = defaultdict(list)
    by_skill_items: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_skill_probs: dict[str, list[np.ndarray]] = defaultdict(list)

    for item, p in zip(raw_items, probs_all):
        by_type_items[item["question_type"]].append(item)
        by_type_probs[item["question_type"]].append(p)
        by_skill_items[item["skill"]].append(item)
        by_skill_probs[item["skill"]].append(p)

    report = {
        "overall": compute_bucket_metrics(raw_items, probs_all),
        "by_type": {
            qt: compute_bucket_metrics(by_type_items[qt], by_type_probs[qt])
            for qt in sorted(by_type_items.keys())
        },
        "by_skill": {
            sk: compute_bucket_metrics(by_skill_items[sk], by_skill_probs[sk])
            for sk in sorted(by_skill_items.keys())
        },
    }
    return report, probs_by_id


def _option_alignment(orig_opts: list[str], rev_opts: list[str]) -> list[int]:
    """rev_opts[j] -> orig_opts içindeki karşılık indeksi döndürür."""
    k = len(orig_opts)
    if len(rev_opts) != k:
        raise ValueError(f"Seçenek sayıları eşleşmiyor: orig={k}, rev={len(rev_opts)}")

    # 1. Tam metin eşleşmesi
    orig_map = {o.strip(): idx for idx, o in enumerate(orig_opts)}
    if len(orig_map) == k and all(o.strip() in orig_map for o in rev_opts):
        return [orig_map[o.strip()] for o in rev_opts]

    # 2. ':' öncesi anahtar eşleşmesi
    orig_keys = {o.split(":", 1)[0].strip(): idx for idx, o in enumerate(orig_opts)}
    rev_keys = [o.split(":", 1)[0].strip() for o in rev_opts]
    if len(orig_keys) == k and all(rk in orig_keys for rk in rev_keys):
        return [orig_keys[rk] for rk in rev_keys]

    # 3. Varsayılan ters sıra
    return [k - 1 - j for j in range(k)]


def compute_symmetry_metrics(
    kor_items: list[dict[str, Any]],
    kor_probs_by_id: dict[str, np.ndarray],
    sim_items: list[dict[str, Any]],
    sim_probs_by_id: dict[str, np.ndarray],
) -> dict[str, Any]:
    """`simetri_test` ile `kor_test` çiftlerini eşleştirip sıra değişmezliği metriklerini hesaplar."""
    kor_by_id = {it["id"]: it for it in kor_items}
    matches: list[float] = []
    l1_diffs: list[float] = []
    unmatched: list[str] = []

    for rev_it in sim_items:
        note = rev_it.get("note", "")
        orig_id = ""
        if note.startswith("symmetry_reverse_of:"):
            orig_id = note.split("symmetry_reverse_of:", 1)[1].strip()
        elif rev_it["id"].endswith("_rev"):
            orig_id = rev_it["id"][:-4]

        if orig_id not in kor_by_id or orig_id not in kor_probs_by_id:
            unmatched.append(rev_it["id"])
            continue

        orig_it = kor_by_id[orig_id]
        orig_p = kor_probs_by_id[orig_id]
        rev_p = sim_probs_by_id[rev_it["id"]]

        perm = _option_alignment(orig_it["options"], rev_it["options"])
        aligned_rev = np.zeros_like(orig_p)
        for rev_j, orig_i in enumerate(perm):
            aligned_rev[orig_i] = rev_p[rev_j]

        pred_orig = int(np.argmax(orig_p))
        pred_rev_aligned = int(np.argmax(aligned_rev))
        matches.append(1.0 if pred_orig == pred_rev_aligned else 0.0)
        l1_diffs.append(float(np.sum(np.abs(orig_p - aligned_rev))))

    return {
        "matched_pairs": len(matches),
        "unmatched_count": len(unmatched),
        "symmetry_choice_match": round(float(np.mean(matches)), 6) if matches else None,
        "symmetry_mean_l1": round(float(np.mean(l1_diffs)), 6) if l1_diffs else None,
        "symmetry_max_l1": round(float(np.max(l1_diffs)), 6) if l1_diffs else None,
    }


def _grid_search_temperature(items: list[dict[str, Any]], t_min: float = 0.05, t_max: float = 10.0) -> tuple[float, float]:
    """Verilen ham logit kümesi üzerinde soft NLL'i en aza indiren sıcaklığı bulur (kaba + ince arama)."""
    if not items:
        return 1.0, float("nan")

    def eval_temp(temp: float) -> float:
        total = 0.0
        for it in items:
            p = record_probs_from_raw(it, temp=temp)
            p_clip = np.clip(p, EPS, 1.0)
            total += float(-np.sum(it["target_probs"] * np.log(p_clip)))
        return total / len(items)

    # Kaba arama: log-ölçekli 200 nokta [0.05, 10.0]
    coarse_grid = np.geomspace(t_min, t_max, num=200)
    best_t = 1.0
    best_nll = float("inf")
    for t in coarse_grid:
        nll = eval_temp(float(t))
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)

    # İnce arama: en iyi nokta çevresinde 121 nokta
    lo = max(t_min, best_t * 0.75)
    hi = min(t_max, best_t * 1.25)
    fine_grid = np.linspace(lo, hi, num=121)
    for t in fine_grid:
        nll = eval_temp(float(t))
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)

    return round(best_t, 5), round(best_nll, 6)


def fit_temperatures_on_val(val_items: list[dict[str, Any]]) -> dict[str, Any]:
    """YALNIZCA val.jsonl ham logit'leriyle genel ve tip bazlı sıcaklık kalibrasyonu yapar."""
    global_t, global_nll = _grid_search_temperature(val_items)
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in val_items:
        by_type[it["question_type"]].append(it)

    temp_by_type: dict[str, float] = {}
    val_nll_by_type: dict[str, float] = {}
    for qt in ("choice", "noul", "score"):
        sub = by_type.get(qt, [])
        if sub:
            t_q, nll_q = _grid_search_temperature(sub)
            temp_by_type[qt] = t_q
            val_nll_by_type[qt] = nll_q
        else:
            temp_by_type[qt] = global_t

    return {
        "temperature": global_t,
        "temperature_by_type": temp_by_type,
        "val_global_soft_nll": global_nll,
        "val_by_type_soft_nll": val_nll_by_type,
        "grid_range": [0.05, 10.0],
        "calibration_n": len(val_items),
    }


def print_summary(tag: str, split_name: str, report: dict[str, Any]) -> None:
    ov = report["overall"]
    print(
        f"[{tag} | {split_name:8s}] n={ov['count']:4d} | acc={ov['accuracy']:.4f} | "
        f"soft_nll={ov['soft_nll']:.4f} | hard_nll={ov['hard_nll']:.4f} | "
        f"brier={ov['brier']:.4f} | ece={ov['ece']:.4f} | tvd={ov['tvd']:.4f}",
        flush=True,
    )
    for qt, m in report["by_type"].items():
        print(
            f"    type={qt:6s} n={m['count']:4d} | acc={m['accuracy']:.4f} | "
            f"soft_nll={m['soft_nll']:.4f} | brier={m['brier']:.4f} | ece={m['ece']:.4f} | tvd={m['tvd']:.4f}",
            flush=True,
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Megazeka-Decision değerlendirme, sıcaklık kalibrasyonu ve simetri denetimi"
    )
    p.add_argument("--model", type=str, default="Mapika/decider-2b", help="Model yolu veya HF ID")
    p.add_argument("--lora", type=Path, default=None, help="Opsiyonel LoRA adaptör klasörü")
    p.add_argument("--decider-config", type=Path, default=None, help="Opsiyonel mevcut decider_config.json (sıcaklık okumak için)")

    p.add_argument("--val", type=Path, default=None, help="val.jsonl yolu")
    p.add_argument("--test-in", type=Path, default=None, help="test_in.jsonl yolu")
    p.add_argument("--kor", type=Path, default=None, help="kor_test.jsonl yolu")
    p.add_argument("--simetri", type=Path, default=None, help="simetri_test.jsonl yolu")

    p.add_argument("--score-mode", type=str, choices=["isolated", "list"], default="isolated", help="score değerlendirme modu")
    p.add_argument("--max-ctx-tokens", type=int, default=2560, help="Belge bağlamı azami token sayısı")
    p.add_argument("--max-options", type=int, default=32, help="Soru başına azami seçenek sayısı")
    p.add_argument("--eval-batch-tokens", type=int, default=8192, help="Değerlendirme token bütçesi")

    p.add_argument("--fit-temp", action="store_true", help="YALNIZCA --val üzerinde sıcaklık kalibrasyonu uygula")
    p.add_argument("--write-config", type=Path, default=None, help="Kalibre sıcaklıkları yazılacak decider_config.json yolu")
    p.add_argument("--out-json", type=Path, required=True, help="Detaylı JSON rapor çıktı yolu")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.fit_temp and args.val is None:
        raise SystemExit("HATA: --fit-temp için --val verilmesi zorunludur (kalibrasyon yalnız val üzerinde yapılır).")

    split_paths = {
        "val": args.val,
        "test_in": args.test_in,
        "kor": args.kor,
        "simetri": args.simetri,
    }
    active_splits = {k: v for k, v in split_paths.items() if v is not None}
    if not active_splits:
        raise SystemExit("HATA: En az bir veri seti (--val, --test-in, --kor veya --simetri) belirtilmelidir.")

    if torch.cuda.is_available():
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.matmul.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[eval] Model yükleniyor: {args.model} | LoRA: {args.lora} | Cihaz: {device}", flush=True)

    tok_src = str(args.lora) if (args.lora is not None and (args.lora / "tokenizer_config.json").exists()) else args.model
    tok = AutoTokenizer.from_pretrained(tok_src)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id if tok.eos_token_id is not None else 0

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        low_cpu_mem_usage=True,
    )
    arch_name = model.__class__.__name__
    if args.lora is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(args.lora))
    model.config.use_cache = False
    model.to(device)
    model.eval()

    # Ham logit toplama
    raw_by_split: dict[str, list[dict[str, Any]]] = {}
    for name, path in active_splits.items():
        t0 = time.time()
        rows = load_jsonl(path)
        print(f"[eval] {name} ({len(rows)} kayıt) için ham logit'ler çıkarılıyor...", flush=True)
        raw_by_split[name] = collect_raw_logits(
            model=model,
            tok=tok,
            rows=rows,
            score_mode=args.score_mode,
            max_ctx_tokens=args.max_ctx_tokens,
            max_options=args.max_options,
            eval_batch_tokens=args.eval_batch_tokens,
            device=device,
        )
        print(f"[eval] {name} tamamlandı ({time.time() - t0:.1f}s)", flush=True)

    # Mevcut config sıcaklığı (varsa ve --fit-temp kapalıysa)
    existing_cfg: dict[str, Any] = {}
    if args.decider_config is not None and args.decider_config.exists():
        with args.decider_config.open("r", encoding="utf-8") as f:
            existing_cfg = json.load(f)

    # 1. Ham (T=1.0) değerlendirme
    raw_reports: dict[str, Any] = {}
    raw_probs_map: dict[str, dict[str, np.ndarray]] = {}
    print("\n=== HAM SONUÇLAR (T = 1.0) ===", flush=True)
    for name, items in raw_by_split.items():
        rep, pmap = score_dataset(items, temp_by_type=None, default_temp=1.0)
        raw_reports[name] = rep
        raw_probs_map[name] = pmap
        print_summary("raw", name, rep)

    if "kor" in raw_by_split and "simetri" in raw_by_split:
        sym_raw = compute_symmetry_metrics(
            raw_by_split["kor"],
            raw_probs_map["kor"],
            raw_by_split["simetri"],
            raw_probs_map["simetri"],
        )
        raw_reports["symmetry"] = sym_raw
        print(
            f"[raw | simetri ] pairs={sym_raw['matched_pairs']} | "
            f"choice_match={sym_raw['symmetry_choice_match']:.4f} | "
            f"mean_l1={sym_raw['symmetry_mean_l1']:.4f}",
            flush=True,
        )

    out_payload: dict[str, Any] = {
        "metadata": {
            "model": args.model,
            "lora": str(args.lora) if args.lora else None,
            "architecture": arch_name,
            "score_mode": args.score_mode,
            "max_ctx_tokens": args.max_ctx_tokens,
            "max_options": args.max_options,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "splits": {k: str(v) for k, v in active_splits.items()},
        },
        "raw": raw_reports,
    }

    # 2. Sıcaklık kalibrasyonu (--fit-temp, YALNIZCA val üzerinde) veya mevcut config ile değerlendirme
    if args.fit_temp:
        print("\n=== SICAKLIK KALİBRASYONU (YALNIZCA --val) ===", flush=True)
        cal_info = fit_temperatures_on_val(raw_by_split["val"])
        out_payload["calibration"] = cal_info
        print(
            f"[cal] global T={cal_info['temperature']:.4f} | "
            f"by_type={cal_info['temperature_by_type']}",
            flush=True,
        )

        # Tip bazlı kalibre rapor (ana kalibre çıktı)
        cal_reports: dict[str, Any] = {}
        cal_probs_map: dict[str, dict[str, np.ndarray]] = {}
        print("\n=== KALİBRE SONUÇLAR (temperature_by_type) ===", flush=True)
        for name, items in raw_by_split.items():
            rep, pmap = score_dataset(
                items,
                temp_by_type=cal_info["temperature_by_type"],
                default_temp=cal_info["temperature"],
            )
            cal_reports[name] = rep
            cal_probs_map[name] = pmap
            print_summary("cal", name, rep)

        if "kor" in raw_by_split and "simetri" in raw_by_split:
            sym_cal = compute_symmetry_metrics(
                raw_by_split["kor"],
                cal_probs_map["kor"],
                raw_by_split["simetri"],
                cal_probs_map["simetri"],
            )
            cal_reports["symmetry"] = sym_cal
            print(
                f"[cal | simetri ] pairs={sym_cal['matched_pairs']} | "
                f"choice_match={sym_cal['symmetry_choice_match']:.4f} | "
                f"mean_l1={sym_cal['symmetry_mean_l1']:.4f}",
                flush=True,
            )
        out_payload["calibrated"] = cal_reports

        # Tek skaler sıcaklık karşılaştırması
        cal_global_reports: dict[str, Any] = {}
        for name, items in raw_by_split.items():
            rep_g, _ = score_dataset(items, temp_by_type=None, default_temp=cal_info["temperature"])
            cal_global_reports[name] = rep_g
        out_payload["calibrated_global"] = cal_global_reports

        # Opsiyonel decider_config.json güncelleme/yazma
        if args.write_config is not None:
            cfg_out: dict[str, Any] = {}
            if args.write_config.exists():
                with args.write_config.open("r", encoding="utf-8") as f:
                    cfg_out = json.load(f)
            elif existing_cfg:
                cfg_out = dict(existing_cfg)
            cfg_out.setdefault("model_name", "Megazeka-Decision-Flash")
            cfg_out.setdefault("base_model", "Mapika/decider-2b")
            cfg_out["architecture"] = arch_name
            cfg_out["layout"] = "plain"
            cfg_out["state_first"] = True
            cfg_out["isolated_levels"] = args.score_mode == "isolated"
            cfg_out["temperature"] = cal_info["temperature"]
            cfg_out["temperature_by_type"] = cal_info["temperature_by_type"]
            cfg_out["calibrated"] = True
            cfg_out["calibration_meta"] = {
                "split": "val",
                "val_path": str(args.val),
                "calibration_n": cal_info["calibration_n"],
                "score_mode": args.score_mode,
                "calibrated_at": datetime.now(timezone.utc).isoformat(),
            }
            args.write_config.parent.mkdir(parents=True, exist_ok=True)
            with args.write_config.open("w", encoding="utf-8") as f:
                json.dump(cfg_out, f, ensure_ascii=False, indent=2)
            print(f"[cal] decider_config.json yazıldı: {args.write_config}", flush=True)

    elif existing_cfg and ("temperature_by_type" in existing_cfg or "temperature" in existing_cfg):
        t_global = float(existing_cfg.get("temperature", 1.0))
        t_by_type = existing_cfg.get("temperature_by_type")
        cfg_reports: dict[str, Any] = {}
        cfg_probs_map: dict[str, dict[str, np.ndarray]] = {}
        print(f"\n=== CONFIG SICAKLIĞIYLA SONUÇLAR (T={t_global}, by_type={t_by_type}) ===", flush=True)
        for name, items in raw_by_split.items():
            rep, pmap = score_dataset(items, temp_by_type=t_by_type, default_temp=t_global)
            cfg_reports[name] = rep
            cfg_probs_map[name] = pmap
            print_summary("cfg", name, rep)
        if "kor" in raw_by_split and "simetri" in raw_by_split:
            cfg_reports["symmetry"] = compute_symmetry_metrics(
                raw_by_split["kor"],
                cfg_probs_map["kor"],
                raw_by_split["simetri"],
                cfg_probs_map["simetri"],
            )
        out_payload["config_calibrated"] = cfg_reports

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with args.out_json.open("w", encoding="utf-8") as f:
        json.dump(out_payload, f, ensure_ascii=False, indent=2)
    print(f"\n[bitti] Rapor kaydedildi: {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
