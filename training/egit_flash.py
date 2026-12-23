#!/usr/bin/env python3
"""Megazeka-Decision Flash — Colab Pro L4 (24 GB, bf16) LoRA eğitim ve birleştirme betiği.

Taban model: Mapika/decider-2b (Qwen3_5ForCausalLM, Apache-2.0)
Format ve kayıp: training/format_decider.py (plain state-first + soft CE + Brier)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from format_decider import (  # noqa: E402
    encode_pack,
    letter_ids,
    pack_documents,
    soft_decision_loss,
)

CANDIDATE_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "in_proj_qkvz",
    "in_proj_ba",
    "out_proj",
]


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


def detect_target_modules(model: nn.Module, candidates: list[str]) -> list[str]:
    """Modelde mevcut olan dikkat/MLP/DeltaNet linear katmanlarını otomatik bulur."""
    present: set[str] = set()
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            leaf = name.split(".")[-1]
            if leaf in candidates:
                present.add(leaf)
    found = [c for c in candidates if c in present]
    if not found:
        raise RuntimeError(
            f"Hiçbir hedef LoRA modülü bulunamadı. Adaylar: {candidates}"
        )
    return found


def build_token_bucket_batches(
    encoded_packs: list[dict[str, Any]],
    max_tokens_per_microbatch: int,
    rng: random.Random | None = None,
) -> list[list[dict[str, Any]]]:
    """Uzunluğa yakın paketleri token bütçesine göre mikro-batch'lere gruplar."""
    valid_packs = [p for p in encoded_packs if p["ids"] and p["slots"]]
    if not valid_packs:
        return []

    if rng is not None:
        # Hafif gürültülü uzunluk sıralaması: padding israfını azaltırken epoch çeşitliliği sağlar
        scored = [
            (len(p["ids"]) + rng.randint(-64, 64), rng.random(), p)
            for p in valid_packs
        ]
        scored.sort(key=lambda x: (x[0], x[1]))
        ordered = [x[2] for x in scored]
    else:
        ordered = sorted(valid_packs, key=lambda p: len(p["ids"]))

    batches: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    cur_max_len = 0

    for pack in ordered:
        plen = len(pack["ids"])
        next_max = max(cur_max_len, plen)
        next_tokens = next_max * (len(cur) + 1)
        if cur and next_tokens > max_tokens_per_microbatch:
            batches.append(cur)
            cur = [pack]
            cur_max_len = plen
        else:
            cur.append(pack)
            cur_max_len = next_max

    if cur:
        batches.append(cur)

    if rng is not None:
        rng.shuffle(batches)
    return batches


def collate_microbatch(
    batch: list[dict[str, Any]],
    pad_id: int,
    device: torch.device,
) -> dict[str, Any]:
    """Bir mikro-batch'i sağdan padding ve slot indeksleriyle tensörleştirir."""
    bsz = len(batch)
    max_len = max(len(p["ids"]) for p in batch)
    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)

    b_idx: list[int] = []
    s_idx: list[int] = []
    probs_rows: list[list[float]] = []
    nopts_rows: list[int] = []
    weights_rows: list[float] = []
    golds_rows: list[int] = []
    qtypes_rows: list[str] = []
    rec_ids_rows: list[str] = []

    for bi, pack in enumerate(batch):
        ids = pack["ids"]
        seq_len = len(ids)
        input_ids[bi, :seq_len] = torch.tensor(ids, dtype=torch.long)
        attention_mask[bi, :seq_len] = 1
        for qi, slot in enumerate(pack["slots"]):
            b_idx.append(bi)
            s_idx.append(slot)
            probs_rows.append(pack["probs"][qi])
            nopts_rows.append(pack["nopts"][qi])
            weights_rows.append(pack["weights"][qi])
            golds_rows.append(pack["golds"][qi])
            qtypes_rows.append(pack["qtypes"][qi])
            rec_ids_rows.append(pack["rec_ids"][qi])

    max_k = max(nopts_rows)
    n_q = len(nopts_rows)
    target_probs = torch.zeros((n_q, max_k), dtype=torch.float32)
    for i, pr in enumerate(probs_rows):
        target_probs[i, : len(pr)] = torch.tensor(pr, dtype=torch.float32)

    return {
        "input_ids": input_ids.to(device, non_blocking=True),
        "attention_mask": attention_mask.to(device, non_blocking=True),
        "b_idx": torch.tensor(b_idx, dtype=torch.long, device=device),
        "s_idx": torch.tensor(s_idx, dtype=torch.long, device=device),
        "target_probs": target_probs.to(device, non_blocking=True),
        "nopts": torch.tensor(nopts_rows, dtype=torch.long, device=device),
        "weights": torch.tensor(weights_rows, dtype=torch.float32, device=device),
        "golds": golds_rows,
        "qtypes": qtypes_rows,
        "rec_ids": rec_ids_rows,
        "max_k": max_k,
    }


def forward_slot_logits(
    model: nn.Module,
    batch_t: dict[str, Any],
    l_ids_all: list[int],
    device: torch.device,
) -> torch.Tensor:
    """Tek ileri geçişte lm_head'i YALNIZCA soru slotlarında çalıştırarak [N_q, K] logit döndürür.

    Not: Tüm dizi [B, T] yerine yalnızca [N_q] slot token'larında lm_head uygulamak
    Qwen3.5'in ~248K vocab'ında ~2-4 GB VRAM ve ciddi hesaplama süresi kazandırır.
    """
    base_lm = model.get_base_model() if hasattr(model, "get_base_model") else model
    l_ids_t = torch.tensor(l_ids_all[: batch_t["max_k"]], dtype=torch.long, device=device)
    if hasattr(base_lm, "model") and hasattr(base_lm, "lm_head"):
        h = base_lm.model(
            input_ids=batch_t["input_ids"],
            attention_mask=batch_t["attention_mask"],
            use_cache=False,
        ).last_hidden_state
        hs = h[batch_t["b_idx"], batch_t["s_idx"]]
        slot_logits = base_lm.lm_head(hs).index_select(-1, l_ids_t)
        softcap = getattr(base_lm.config, "final_logit_softcapping", None)
        if softcap:
            slot_logits = torch.tanh(slot_logits / float(softcap)) * float(softcap)
        return slot_logits

    outputs = model(
        input_ids=batch_t["input_ids"],
        attention_mask=batch_t["attention_mask"],
        use_cache=False,
    )
    slot_full = outputs.logits[batch_t["b_idx"], batch_t["s_idx"]]
    return slot_full.index_select(-1, l_ids_t)


@torch.no_grad()
def evaluate_validation(
    model: nn.Module,
    val_rows: list[dict[str, Any]],
    val_batches: list[list[dict[str, Any]]],
    pad_id: int,
    l_ids_all: list[int],
    brier_w: float,
    device: torch.device,
) -> dict[str, Any]:
    """Epoch sonu val.jsonl üzerinde hızlı doğrulama (loss + accuracy)."""
    model.eval()
    total_loss_sum = 0.0
    total_ce_sum = 0.0
    total_brier_sum = 0.0
    total_w_sum = 0.0

    # Doğruluk için isolated score düzeylerini ana kayıt kimliğinde birleştir
    val_gold_by_id: dict[str, int] = {}
    for r in val_rows:
        rid = str(r.get("id", ""))
        probs = r["decider_probs"]
        val_gold_by_id[rid] = int(r.get("gold_idx", max(range(len(probs)), key=probs.__getitem__)))

    iso_score_yes: dict[str, dict[int, float]] = defaultdict(dict)
    direct_correct = 0
    direct_total = 0

    for mb in val_batches:
        batch_t = collate_microbatch(mb, pad_id=pad_id, device=device)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            slot_logits = forward_slot_logits(model, batch_t, l_ids_all, device)
            loss, ce, brier = soft_decision_loss(
                slot_logits,
                batch_t["target_probs"],
                batch_t["nopts"],
                weights=batch_t["weights"],
                brier_w=brier_w,
            )

        w_sum = float(batch_t["weights"].sum().item())
        total_loss_sum += float(loss.item()) * w_sum
        total_ce_sum += float(ce.item()) * w_sum
        total_brier_sum += float(brier.item()) * w_sum
        total_w_sum += w_sum

        # Olasılıkları hesapla
        logits_cpu = slot_logits.float().cpu()
        nopts_cpu = batch_t["nopts"].cpu().tolist()
        golds_list = batch_t["golds"]
        qtypes_list = batch_t["qtypes"]
        rec_ids_list = batch_t["rec_ids"]

        for i in range(len(nopts_cpu)):
            k = nopts_cpu[i]
            probs_i = torch.softmax(logits_cpu[i, :k], dim=-1).tolist()
            qtype = qtypes_list[i]
            rid = rec_ids_list[i]
            if qtype == "score_iso" and "#lvl" in rid:
                base_id, lvl_str = rid.rsplit("#lvl", 1)
                # Isolated score'da rng=None olduğu için options=["no", "yes"] -> index 1 = yes
                iso_score_yes[base_id][int(lvl_str)] = float(probs_i[1])
            else:
                pred = max(range(k), key=probs_i.__getitem__)
                if pred == golds_list[i]:
                    direct_correct += 1
                direct_total += 1

    iso_correct = 0
    iso_total = 0
    for base_id, lvl_map in iso_score_yes.items():
        if base_id not in val_gold_by_id:
            continue
        max_lvl = max(lvl_map.keys()) + 1
        scores = [lvl_map.get(j, 0.0) for j in range(max_lvl)]
        pred = max(range(len(scores)), key=scores.__getitem__)
        if pred == val_gold_by_id[base_id]:
            iso_correct += 1
        iso_total += 1

    total_n = direct_total + iso_total
    total_correct = direct_correct + iso_correct
    denom = max(total_w_sum, 1e-8)

    return {
        "val_loss": total_loss_sum / denom,
        "val_ce": total_ce_sum / denom,
        "val_brier": total_brier_sum / denom,
        "val_acc": (total_correct / total_n) if total_n > 0 else 0.0,
        "val_count": total_n,
    }


def cosine_lr_multiplier(step: int, warmup_steps: int, total_steps: int, min_ratio: float = 0.05) -> float:
    if total_steps <= 0:
        return 1.0
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    progress = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_ratio + (1.0 - min_ratio) * cosine


def build_decider_config(
    args: argparse.Namespace,
    architecture: str,
    target_modules: list[str],
    best_epoch: int,
    best_val_loss: float,
    best_val_acc: float,
) -> dict[str, Any]:
    return {
        "model_name": "Megazeka-Decision-Flash",
        "base_model": args.model,
        "architecture": architecture,
        "layout": "plain",
        "state_first": True,
        "isolated_levels": True,
        "temperature": 1.0,
        "temperature_by_type": {
            "choice": 1.0,
            "noul": 1.0,
            "score": 1.0,
        },
        "calibrated": False,
        "max_ctx_tokens": args.max_ctx_tokens,
        "max_options": args.max_options,
        "training": {
            "train_file": str(args.train),
            "val_file": str(args.val),
            "epochs": args.epochs,
            "best_epoch": best_epoch,
            "best_val_loss": round(best_val_loss, 6),
            "best_val_acc": round(best_val_acc, 6),
            "lora_r": args.r,
            "lora_alpha": args.lora_alpha,
            "lora_dropout": args.lora_dropout,
            "target_modules": target_modules,
            "train_lm_head": args.train_lm_head,
            "lr": args.lr,
            "brier_w": args.brier_w,
            "score_mode": args.score_mode,
        },
        "license": "CC-BY-NC-SA-4.0",
        "base_license": "Apache-2.0",
        "author": "Mustafa Karatüm",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }


def merge_lora_to_bf16(
    base_model_id: str,
    lora_dir: Path,
    merged_dir: Path,
    tok: Any,
) -> str:
    """En iyi LoRA ağırlıklarını taban bf16 modele birleştirip kaydeder."""
    print(f"[merge] Taban model CPU bf16 olarak yükleniyor: {base_model_id}", flush=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        low_cpu_mem_usage=True,
    )
    arch = base_model.__class__.__name__
    print(f"[merge] LoRA adaptörü yükleniyor: {lora_dir}", flush=True)
    peft_model = PeftModel.from_pretrained(base_model, str(lora_dir))
    merged_model = peft_model.merge_and_unload()
    merged_model.config.use_cache = True

    merged_dir.mkdir(parents=True, exist_ok=True)
    print(f"[merge] Birleştirilmiş bf16 model kaydediliyor: {merged_dir}", flush=True)
    merged_model.save_pretrained(str(merged_dir), safe_serialization=True)
    tok.save_pretrained(str(merged_dir))

    del merged_model, peft_model, base_model
    gc.collect()
    return arch


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Megazeka-Decision Flash — Colab L4 bf16 LoRA eğitimi"
    )
    p.add_argument("--model", type=str, default="Mapika/decider-2b", help="Taban Hugging Face model ID veya yerel yol")
    p.add_argument("--train", type=Path, required=True, help="Eğitim JSONL dosyası")
    p.add_argument("--val", type=Path, required=True, help="Doğrulama JSONL dosyası (val.jsonl)")
    p.add_argument("--out-dir", type=Path, required=True, help="Çıktı klasörü")

    # LoRA
    p.add_argument("--r", type=int, default=32, help="LoRA rank (varsayılan: 32)")
    p.add_argument("--lora-alpha", type=int, default=64, help="LoRA alpha (varsayılan: 64)")
    p.add_argument("--lora-dropout", type=float, default=0.05, help="LoRA dropout (varsayılan: 0.05)")
    p.add_argument("--train-lm-head", action="store_true", help="lm_head katmanını da eğit (varsayılan: dondurulmuş)")

    # Paketleme
    p.add_argument("--max-qs-per-pack", type=int, default=6, help="Paket başına azami soru sayısı")
    p.add_argument("--score-mode", type=str, choices=["isolated", "list", "both"], default="both", help="Eğitimde score biçimi")
    p.add_argument("--max-ctx-tokens", type=int, default=2560, help="Belge bağlamı azami token sayısı")
    p.add_argument("--max-options", type=int, default=32, help="Soru başına azami seçenek sayısı")
    p.add_argument("--single-q-prob", type=float, default=0.15, help="Tekil soru paketi olasılığı")

    # Eğitim hiperparametreleri
    p.add_argument("--epochs", type=int, default=3, help="Epoch sayısı")
    p.add_argument("--max-tokens-per-microbatch", type=int, default=4096, help="Mikro-batch token bütçesi")
    p.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation adımı")
    p.add_argument("--lr", type=float, default=1e-4, help="AdamW öğrenme oranı")
    p.add_argument("--weight-decay", type=float, default=0.01, help="AdamW ağırlık çürümesi")
    p.add_argument("--warmup-ratio", type=float, default=0.05, help="Warmup oranı")
    p.add_argument("--grad-clip", type=float, default=1.0, help="Gradient norm kırpma sınırı")
    p.add_argument("--brier-w", type=float, default=0.25, help="Brier kalibrasyon kaybı ağırlığı")
    p.add_argument("--seed", type=int, default=42, help="Rastgele tohum")
    p.add_argument("--log-every", type=int, default=25, help="Kaç optimizer adımında bir log yazılacağı")
    p.add_argument("--skip-merge", action="store_true", help="Eğitim sonrası merged_bf16 birleştirmesini atla")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # Rastgelelik tohumları
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        # Colab L4 cuDNN SDPA emniyeti
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[init] Cihaz: {device} | PyTorch: {torch.__version__}", flush=True)
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        print(f"[init] GPU: {props.name} ({props.total_memory / (1024**3):.1f} GB) | cuDNN SDP kapalı", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    lora_best_dir = args.out_dir / "lora_best"
    merged_dir = args.out_dir / "merged_bf16"
    history_path = args.out_dir / "train_history.json"

    # Veri yükleme
    train_rows = load_jsonl(args.train)
    val_rows = load_jsonl(args.val)
    print(f"[data] Train satır: {len(train_rows)} | Val satır: {len(val_rows)}", flush=True)

    # Tokenizer & model
    print(f"[model] Tokenizer ve taban model yükleniyor: {args.model}", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id if tok.eos_token_id is not None else 0
    pad_id = int(tok.pad_token_id)
    l_ids_all = letter_ids(tok)
    print(f"[model] Tek-token seçenek harfi sayısı: {len(l_ids_all)} | pad_id={pad_id}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        low_cpu_mem_usage=True,
    )
    arch_name = model.__class__.__name__
    model.config.use_cache = False
    model.to(device)

    target_modules = detect_target_modules(model, CANDIDATE_TARGET_MODULES)
    print(f"[lora] Mimari: {arch_name} | Otomatik target_modules: {target_modules}", flush=True)

    modules_to_save = ["lm_head"] if args.train_lm_head else None
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=target_modules,
        modules_to_save=modules_to_save,
        bias="none",
    )
    model = get_peft_model(model, lora_cfg)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(
        f"[lora] Eğitilebilir parametre: {trainable_params:,} / {total_params:,} "
        f"({100.0 * trainable_params / max(1, total_params):.2f}%) | train_lm_head={args.train_lm_head}",
        flush=True,
    )

    # Doğrulama paketlerini bir kez deterministik hazırla (isolated score, rng=None)
    val_packs = pack_documents(
        val_rows,
        max_qs_per_pack=args.max_qs_per_pack,
        single_q_prob=0.0,
        score_mode="isolated",
        rng=None,
    )
    val_encoded = [
        encode_pack(
            s,
            qs,
            tok,
            rng=None,
            max_ctx_tokens=args.max_ctx_tokens,
            max_options=args.max_options,
        )
        for s, qs in val_packs
    ]
    val_batches = build_token_bucket_batches(
        val_encoded,
        max_tokens_per_microbatch=args.max_tokens_per_microbatch,
        rng=None,
    )
    print(f"[val] Doğrulama paketi: {len(val_encoded)} | Mikro-batch: {len(val_batches)}", flush=True)

    # Epoch 1 paketlemesini önceden kurup toplam adım tahmini yap
    def prepare_epoch_batches(epoch_idx: int) -> tuple[list[list[dict[str, Any]]], int]:
        ep_rng = random.Random(args.seed + epoch_idx * 1009)
        packs = pack_documents(
            train_rows,
            max_qs_per_pack=args.max_qs_per_pack,
            single_q_prob=args.single_q_prob,
            score_mode=args.score_mode,
            rng=ep_rng,
        )
        encoded = [
            encode_pack(
                s,
                qs,
                tok,
                rng=ep_rng,
                max_ctx_tokens=args.max_ctx_tokens,
                max_options=args.max_options,
            )
            for s, qs in packs
        ]
        batches = build_token_bucket_batches(
            encoded,
            max_tokens_per_microbatch=args.max_tokens_per_microbatch,
            rng=ep_rng,
        )
        return batches, len(encoded)

    first_batches, first_pack_count = prepare_epoch_batches(1)
    est_steps_per_epoch = max(1, math.ceil(len(first_batches) / args.grad_accum))
    total_opt_steps = est_steps_per_epoch * args.epochs
    warmup_steps = max(1, int(round(total_opt_steps * args.warmup_ratio)))
    print(
        f"[sched] Tahmini adım/epoch: {est_steps_per_epoch} | Toplam adım: {total_opt_steps} | Warmup: {warmup_steps}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    history: dict[str, Any] = {
        "config": {
            "model": args.model,
            "architecture": arch_name,
            "train": str(args.train),
            "val": str(args.val),
            "epochs": args.epochs,
            "r": args.r,
            "lora_alpha": args.lora_alpha,
            "lora_dropout": args.lora_dropout,
            "target_modules": target_modules,
            "train_lm_head": args.train_lm_head,
            "max_qs_per_pack": args.max_qs_per_pack,
            "score_mode": args.score_mode,
            "max_ctx_tokens": args.max_ctx_tokens,
            "max_options": args.max_options,
            "max_tokens_per_microbatch": args.max_tokens_per_microbatch,
            "grad_accum": args.grad_accum,
            "lr": args.lr,
            "warmup_ratio": args.warmup_ratio,
            "grad_clip": args.grad_clip,
            "brier_w": args.brier_w,
            "seed": args.seed,
            "trainable_params": trainable_params,
            "total_params": total_params,
        },
        "started_at": datetime.now(timezone.utc).isoformat(),
        "epochs": [],
        "steps": [],
    }

    # Başlangıç val ölçümü (epoch 0)
    t0 = time.time()
    init_val = evaluate_validation(model, val_rows, val_batches, pad_id, l_ids_all, args.brier_w, device)
    print(
        f"[val epoch 0] loss={init_val['val_loss']:.4f} ce={init_val['val_ce']:.4f} "
        f"brier={init_val['val_brier']:.4f} acc={init_val['val_acc']:.4f} ({time.time() - t0:.1f}s)",
        flush=True,
    )
    history["init_val"] = init_val

    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_epoch = 0
    global_opt_step = 0

    for epoch in range(1, args.epochs + 1):
        ep_start = time.time()
        if epoch == 1:
            train_batches, n_packs = first_batches, first_pack_count
        else:
            train_batches, n_packs = prepare_epoch_batches(epoch)

        print(
            f"\n[epoch {epoch}/{args.epochs}] Taze permütasyonlu paket: {n_packs} | Mikro-batch: {len(train_batches)}",
            flush=True,
        )

        model.train()
        optimizer.zero_grad(set_to_none=True)

        ep_loss_sum = 0.0
        ep_ce_sum = 0.0
        ep_brier_sum = 0.0
        ep_mb_count = 0

        # Mikro-batch'leri grad_accum gruplarına ayır (son grup eksikse tam ölçeklenir)
        n_mb = len(train_batches)
        for group_start in range(0, n_mb, args.grad_accum):
            group = train_batches[group_start : group_start + args.grad_accum]
            actual_accum = len(group)

            group_loss = 0.0
            group_ce = 0.0
            group_brier = 0.0

            for mb in group:
                batch_t = collate_microbatch(mb, pad_id=pad_id, device=device)
                with torch.amp.autocast(
                    device_type="cuda",
                    dtype=torch.bfloat16,
                    enabled=(device.type == "cuda"),
                ):
                    slot_logits = forward_slot_logits(model, batch_t, l_ids_all, device)
                    loss, ce, brier = soft_decision_loss(
                        slot_logits,
                        batch_t["target_probs"],
                        batch_t["nopts"],
                        weights=batch_t["weights"],
                        brier_w=args.brier_w,
                    )

                if not torch.isfinite(loss):
                    print(
                        f"[uyarı] Sonlu olmayan kayıp tespit edildi (epoch={epoch}, step={global_opt_step}), mikro-batch atlandı.",
                        flush=True,
                    )
                    continue

                (loss / actual_accum).backward()

                loss_v = float(loss.item())
                ce_v = float(ce.item())
                brier_v = float(brier.item())
                group_loss += loss_v / actual_accum
                group_ce += ce_v / actual_accum
                group_brier += brier_v / actual_accum

                ep_loss_sum += loss_v
                ep_ce_sum += ce_v
                ep_brier_sum += brier_v
                ep_mb_count += 1

            # LR güncellemesi (cosine + warmup)
            lr_mult = cosine_lr_multiplier(global_opt_step, warmup_steps, total_opt_steps)
            cur_lr = args.lr * lr_mult
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    args.grad_clip,
                ).item()
            )
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            global_opt_step += 1

            if global_opt_step % args.log_every == 0 or (group_start + actual_accum) >= n_mb:
                step_rec = {
                    "epoch": epoch,
                    "step": global_opt_step,
                    "loss": round(group_loss, 5),
                    "ce": round(group_ce, 5),
                    "brier": round(group_brier, 5),
                    "lr": cur_lr,
                    "grad_norm": round(grad_norm, 4),
                }
                history["steps"].append(step_rec)
                print(
                    f"  step {global_opt_step}/{total_opt_steps} | loss={group_loss:.4f} "
                    f"(ce={group_ce:.4f}, brier={group_brier:.4f}) | lr={cur_lr:.2e} | gnorm={grad_norm:.2f}",
                    flush=True,
                )

        # Epoch sonu doğrulama
        val_t0 = time.time()
        val_metrics = evaluate_validation(model, val_rows, val_batches, pad_id, l_ids_all, args.brier_w, device)
        val_dur = time.time() - val_t0
        ep_dur = time.time() - ep_start

        train_loss_avg = ep_loss_sum / max(1, ep_mb_count)
        train_ce_avg = ep_ce_sum / max(1, ep_mb_count)
        train_brier_avg = ep_brier_sum / max(1, ep_mb_count)

        improved = val_metrics["val_loss"] < best_val_loss
        if improved:
            best_val_loss = val_metrics["val_loss"]
            best_val_acc = val_metrics["val_acc"]
            best_epoch = epoch
            lora_best_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(lora_best_dir))
            tok.save_pretrained(str(lora_best_dir))
            print(
                f"[best] Yeni en iyi val_loss={best_val_loss:.4f} (acc={best_val_acc:.4f}) -> {lora_best_dir}",
                flush=True,
            )

        ep_summary = {
            "epoch": epoch,
            "train_loss": train_loss_avg,
            "train_ce": train_ce_avg,
            "train_brier": train_brier_avg,
            **val_metrics,
            "improved": improved,
            "epoch_sec": round(ep_dur, 1),
            "val_sec": round(val_dur, 1),
            "global_step": global_opt_step,
        }
        history["epochs"].append(ep_summary)
        history["best_epoch"] = best_epoch
        history["best_val_loss"] = best_val_loss
        history["best_val_acc"] = best_val_acc

        print(
            f"[epoch {epoch} özet] train_loss={train_loss_avg:.4f} | val_loss={val_metrics['val_loss']:.4f} "
            f"| val_acc={val_metrics['val_acc']:.4f} | süre={ep_dur:.1f}s",
            flush=True,
        )

        # Her epoch sonunda geçmişi diske yaz
        with history_path.open("w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, indent=2)

    # Eğitim nesnelerini serbest bırak
    del model, optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # LoRA -> bf16 merge
    merged_arch = arch_name
    if not args.skip_merge:
        merged_arch = merge_lora_to_bf16(args.model, lora_best_dir, merged_dir, tok)

    # decider_config.json yaz
    cfg = build_decider_config(
        args=args,
        architecture=merged_arch,
        target_modules=target_modules,
        best_epoch=best_epoch,
        best_val_loss=best_val_loss,
        best_val_acc=best_val_acc,
    )
    out_cfg_path = args.out_dir / "decider_config.json"
    with out_cfg_path.open("w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    if merged_dir.exists():
        with (merged_dir / "decider_config.json").open("w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)

    history["finished_at"] = datetime.now(timezone.utc).isoformat()
    history["outputs"] = {
        "lora_best": str(lora_best_dir),
        "merged_bf16": str(merged_dir) if not args.skip_merge else None,
        "decider_config": str(out_cfg_path),
    }
    with history_path.open("w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

    print(
        f"\n[bitti] En iyi epoch={best_epoch}, val_loss={best_val_loss:.4f}, val_acc={best_val_acc:.4f}\n"
        f"  LoRA:   {lora_best_dir}\n"
        f"  Merged: {merged_dir if not args.skip_merge else '(atlandı)'}\n"
        f"  Config: {out_cfg_path}\n"
        f"  Geçmiş: {history_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
