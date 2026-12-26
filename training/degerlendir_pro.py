#!/usr/bin/env python3
"""Megazeka-Decision Pro v1 — Değerlendirme, sıcaklık kalibrasyonu ve simetri denetim betiği.

Taban `t-tech/T-Decision-1-4B` veya fine-tune edilmiş `Megazeka-Decision Pro v1` modelini
`val`, `test_in`, `kor_test`, `simetri_test` üzerinde birebir Flash v1 metrikleriyle ölçer.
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
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from egit_pro import (  # noqa: E402
    build_batches,
    collate_batch,
    enable_bidirectional_full_attention,
    forward_last_full_logits,
    verify_noncausal_batch_safety,
)
from format_tdecision import (  # noqa: E402
    encode_tdecision_record,
    load_new256_token_ids,
)

EPS = 1e-12


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def softmax_np(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    t = max(float(temp), 1e-6)
    z = logits.astype(np.float64) / t
    z = z - np.max(z)
    ex = np.exp(z)
    s = float(np.sum(ex))
    return (ex / s) if (s > 0 and math.isfinite(s)) else np.full_like(z, 1.0 / len(z))


def compute_ece_10bin(confidences: list[float], corrects: list[float]) -> float:
    n = len(confidences)
    if n == 0:
        return 0.0
    conf = np.asarray(confidences, dtype=np.float64)
    corr = np.asarray(corrects, dtype=np.float64)
    ece = 0.0
    for b in range(10):
        lo = b / 10.0
        hi = (b + 1) / 10.0
        mask = (conf >= lo) & (conf <= hi if b == 9 else conf < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(corr[mask])) - float(np.mean(conf[mask])))
    return float(ece)


def evaluate_probs(
    raw_items: list[dict[str, Any]],
    temp_by_type: dict[str, float],
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    n = len(raw_items)
    if n == 0:
        return {}, {}

    def calc_subset(sub: list[dict[str, Any]]) -> dict[str, Any]:
        confs: list[float] = []
        corrs: list[float] = []
        soft_nlls: list[float] = []
        hard_nlls: list[float] = []
        briers: list[float] = []
        tvds: list[float] = []
        masses: list[float] = []
        for it in sub:
            t = temp_by_type.get(it["qtype"], 1.0)
            p = softmax_np(it["raw_logits"], temp=t)
            q = it["target_probs"]
            gold = it["gold"]
            pred = int(np.argmax(p))
            confs.append(float(p[pred]))
            corrs.append(1.0 if pred == gold else 0.0)
            soft_nlls.append(float(-np.sum(q * np.log(np.clip(p, EPS, 1.0)))))
            hard_nlls.append(float(-math.log(max(float(p[gold]), EPS))))
            briers.append(float(np.sum((p - q) ** 2)))
            tvds.append(float(0.5 * np.sum(np.abs(p - q))))
            masses.append(float(it["label_mass"]))
        return {
            "n": len(sub),
            "accuracy": round(float(np.mean(corrs)), 6),
            "soft_nll": round(float(np.mean(soft_nlls)), 6),
            "hard_nll": round(float(np.mean(hard_nlls)), 6),
            "brier": round(float(np.mean(briers)), 6),
            "ece": round(compute_ece_10bin(confs, corrs), 6),
            "tvd": round(float(np.mean(tvds)), 6),
            "mean_label_mass": round(float(np.mean(masses)), 6),
        }

    overall = calc_subset(raw_items)
    by_type: dict[str, Any] = {}
    for qt in sorted({it["qtype"] for it in raw_items}):
        by_type[qt] = calc_subset([it for it in raw_items if it["qtype"] == qt])

    by_skill: dict[str, Any] = {}
    for sk in sorted({it["skill"] for it in raw_items}):
        by_skill[sk] = calc_subset([it for it in raw_items if it["skill"] == sk])

    probs_by_id: dict[str, np.ndarray] = {}
    for it in raw_items:
        t = temp_by_type.get(it["qtype"], 1.0)
        probs_by_id[it["rec_id"]] = softmax_np(it["raw_logits"], temp=t)

    return {**overall, "by_type": by_type, "by_skill": by_skill}, probs_by_id


def compute_symmetry(kor_probs: dict[str, np.ndarray], sym_probs: dict[str, np.ndarray]) -> dict[str, Any]:
    matches = 0
    l1s: list[float] = []
    for sym_id, sp in sym_probs.items():
        base_id = sym_id[:-4] if sym_id.endswith("_rev") else sym_id
        if base_id not in kor_probs:
            continue
        kp = kor_probs[base_id]
        sp_aligned = sp[::-1]
        if len(kp) != len(sp_aligned):
            continue
        if int(np.argmax(kp)) == int(np.argmax(sp_aligned)):
            matches += 1
        l1s.append(float(np.sum(np.abs(kp - sp_aligned))))
    return {
        "pairs": len(l1s),
        "symmetry_choice_match": round(matches / max(1, len(l1s)), 6),
        "symmetry_mean_l1": round(float(np.mean(l1s)) if l1s else 0.0, 6),
        "symmetry_max_l1": round(float(np.max(l1s)) if l1s else 0.0, 6),
    }


def fit_temperature_1d(items: list[dict[str, Any]]) -> float:
    if not items:
        return 1.0

    def soft_nll_at(t: float) -> float:
        s = 0.0
        for it in items:
            p = softmax_np(it["raw_logits"], temp=t)
            s += float(-np.sum(it["target_probs"] * np.log(np.clip(p, EPS, 1.0))))
        return s / len(items)

    # Kaba log-grid + ince arama
    grid = np.geomspace(0.25, 4.0, 60)
    best_t = float(min(grid, key=soft_nll_at))
    fine = np.linspace(max(0.1, best_t * 0.8), best_t * 1.25, 50)
    best_t = float(min(fine, key=soft_nll_at))
    return round(best_t, 5)


@torch.no_grad()
def collect_raw_items(
    model: Any,
    tok: Any,
    rows: list[dict[str, Any]],
    label_ids_t: torch.Tensor,
    max_seq_tokens: int,
    max_options: int,
    max_tokens_per_batch: int,
    max_batch_size: int,
    device: torch.device,
) -> list[dict[str, Any]]:
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    encoded = [
        encode_tdecision_record(r, tok, rng=None, max_seq_tokens=max_seq_tokens, max_options=max_options, ozgun_weight=1.0)
        for r in rows
    ]
    # Orijinal indeksleri koru
    for idx, ex in enumerate(encoded):
        ex["_orig_idx"] = idx

    batches = build_batches(encoded, max_tokens_per_batch, max_batch_size=max_batch_size, rng=None)
    results: list[dict[str, Any] | None] = [None] * len(encoded)

    model.eval()
    t_loop = time.time()
    for bi_idx, mb in enumerate(batches, start=1):
        bt = collate_batch(mb, pad_id=pad_id, device=device)
        l_ids_k = label_ids_t[: bt["max_k"]]
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            fl = forward_last_full_logits(model, bt["input_ids"], bt["attention_mask"], bt["slots"])
        fl_f32 = fl.float()
        log_p_vocab = torch.log_softmax(fl_f32, dim=-1)
        allowed_logits = fl_f32.index_select(-1, l_ids_k).cpu().numpy()
        allowed_log_p = log_p_vocab.index_select(-1, l_ids_k).cpu().numpy()

        for i, ex in enumerate(mb):
            k = ex["nopt"]
            lg = allowed_logits[i, :k].astype(np.float64)
            lp = allowed_log_p[i, :k].astype(np.float64)
            mass = float(np.sum(np.exp(np.clip(lp, -40.0, 0.0))))
            results[ex["_orig_idx"]] = {
                "rec_id": ex["rec_id"],
                "qtype": ex["qtype"],
                "skill": ex["skill"],
                "gold": ex["gold"],
                "target_probs": np.asarray(ex["probs"], dtype=np.float64),
                "raw_logits": lg,
                "label_mass": mass,
            }
        if bi_idx % 50 == 0 or bi_idx == len(batches):
            print(f"    [eval batch {bi_idx}/{len(batches)}] {time.time() - t_loop:.1f}s", flush=True)

    return [r for r in results if r is not None]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--lora", type=Path, default=None)
    ap.add_argument("--val", type=Path, default=None)
    ap.add_argument("--test-in", type=Path, default=None)
    ap.add_argument("--kor", type=Path, default=None)
    ap.add_argument("--simetri", type=Path, default=None)
    ap.add_argument("--max-seq-tokens", type=int, default=2560)
    ap.add_argument("--max-options", type=int, default=32)
    ap.add_argument("--eval-batch-tokens", type=int, default=4096)
    ap.add_argument("--max-batch-size", type=int, default=4)
    ap.add_argument("--fit-temp", action="store_true")
    ap.add_argument("--write-config", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    print(f"[eval] Model yükleniyor: {args.model} (lora={args.lora}) | device={device}", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    label_ids_list = load_new256_token_ids(args.model, tok)
    label_ids_t = torch.tensor(label_ids_list, dtype=torch.long, device=device)

    model = AutoModelForImageTextToText.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map={"": device},
        low_cpu_mem_usage=True,
    )
    if args.lora is not None:
        model = PeftModel.from_pretrained(model, str(args.lora))
    n_bidir = enable_bidirectional_full_attention(model)
    print(f"[eval bidir] {n_bidir} full_attention katmanında is_causal=False etkinleştirildi.", flush=True)
    model.eval()

    # Batch parity testi
    eff_bsz = args.max_batch_size
    first_path = args.kor or args.val or args.test_in
    if first_path is not None and eff_bsz > 1:
        sample_rows = load_jsonl(first_path)[:16]
        encs = [encode_tdecision_record(r, tok, rng=None, max_seq_tokens=args.max_seq_tokens, max_options=args.max_options) for r in sample_rows]
        encs.sort(key=lambda x: len(x["ids"]))
        safe, diff = verify_noncausal_batch_safety(model, encs[0], encs[-1], pad_id, label_ids_t, device)
        print(f"[eval check] is_causal=False batch=2 parity diff={diff:.5f} safe={safe}", flush=True)
        if not safe:
            eff_bsz = 1

    split_paths = [
        ("val", args.val),
        ("test_in", args.test_in),
        ("kor_test", args.kor),
        ("simetri_test", args.simetri),
    ]
    raw_by_split: dict[str, list[dict[str, Any]]] = {}
    for name, path in split_paths:
        if path is None:
            continue
        st0 = time.time()
        rows = load_jsonl(path)
        raw_by_split[name] = collect_raw_items(
            model, tok, rows, label_ids_t, args.max_seq_tokens, args.max_options, args.eval_batch_tokens, eff_bsz, device
        )
        print(f"[eval] {name} ({len(rows)} soru) toplandı ({time.time() - st0:.1f}s)", flush=True)

    raw_temps = {"choice": 1.0, "noul": 1.0, "score": 1.0}
    raw_report: dict[str, Any] = {}
    raw_probs: dict[str, dict[str, np.ndarray]] = {}
    for name, items in raw_by_split.items():
        rep, pr = evaluate_probs(items, raw_temps)
        raw_report[name] = rep
        raw_probs[name] = pr
        print(
            f"  [HAM {name}] acc={rep['accuracy']*100:.2f}% | soft_nll={rep['soft_nll']:.4f} "
            f"| brier={rep['brier']:.4f} | ece={rep['ece']:.4f} | mass={rep['mean_label_mass']:.4f}",
            flush=True,
        )
    if "kor_test" in raw_probs and "simetri_test" in raw_probs:
        raw_report["symmetry"] = compute_symmetry(raw_probs["kor_test"], raw_probs["simetri_test"])
        print(f"  [HAM symmetry] {raw_report['symmetry']}", flush=True)

    calibration: dict[str, Any] = {"fitted": False, "temperature": 1.0, "temperature_by_type": dict(raw_temps)}
    cal_report: dict[str, Any] = {}
    cal_global_report: dict[str, Any] = {}

    if args.fit_temp and "val" in raw_by_split:
        val_items = raw_by_split["val"]
        t_global = fit_temperature_1d(val_items)
        t_by_type = {
            qt: fit_temperature_1d([it for it in val_items if it["qtype"] == qt])
            for qt in ["choice", "noul", "score"]
        }
        calibration = {
            "fitted": True,
            "fitted_on": "val",
            "temperature": t_global,
            "temperature_by_type": t_by_type,
        }
        print(f"[cal] val sıcaklıkları: global={t_global} | by_type={t_by_type}", flush=True)

        cal_probs: dict[str, dict[str, np.ndarray]] = {}
        cal_g_probs: dict[str, dict[str, np.ndarray]] = {}
        for name, items in raw_by_split.items():
            r_bt, p_bt = evaluate_probs(items, t_by_type)
            r_gl, p_gl = evaluate_probs(items, {"choice": t_global, "noul": t_global, "score": t_global})
            cal_report[name] = r_bt
            cal_probs[name] = p_bt
            cal_global_report[name] = r_gl
            cal_g_probs[name] = p_gl
        if "kor_test" in cal_probs and "simetri_test" in cal_probs:
            cal_report["symmetry"] = compute_symmetry(cal_probs["kor_test"], cal_probs["simetri_test"])
            cal_global_report["symmetry"] = compute_symmetry(cal_g_probs["kor_test"], cal_g_probs["simetri_test"])

        if args.write_config is not None:
            cfg_data: dict[str, Any] = {}
            if args.write_config.exists():
                cfg_data = json.loads(args.write_config.read_text(encoding="utf-8"))
            cfg_data["temperature"] = t_global
            cfg_data["temperature_by_type"] = t_by_type
            cfg_data["recommended_temp_mode"] = "raw"
            cfg_data["calibration_note"] = (
                "Keskin karar/güven eşikleri için T=1.0 (ham), öğretmen yumuşak dağılım uyumu için temperature_by_type önerilir."
            )
            args.write_config.parent.mkdir(parents=True, exist_ok=True)
            args.write_config.write_text(json.dumps(cfg_data, ensure_ascii=False, indent=2), encoding="utf-8")

    out = {
        "metadata": {
            "model": args.model,
            "lora": str(args.lora) if args.lora else None,
            "prompt_format": "t-decision-1",
            "eff_batch_size": eff_bsz,
            "elapsed_sec": round(time.time() - t0, 1),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        },
        "raw": raw_report,
        "calibration": calibration,
        "calibrated": cal_report,
        "calibrated_global": cal_global_report,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[eval] Rapor yazıldı: {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
