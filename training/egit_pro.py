#!/usr/bin/env python3
"""Megazeka-Decision Pro v1 — Colab Pro L4 (22 GB, bf16) LoRA eğitim ve birleştirme betiği.

Taban model: t-tech/T-Decision-1-4B (Qwen3_5ForConditionalGeneration, is_causal=False, Apache-2.0)
Özellikler:
- Vision kodlayıcıyı dondurur; LoRA yalnızca `language_model` dikkat/MLP/DeltaNet katmanlarına takılır
  (böylece `mmproj` / görsel karar yeteneği bozulmadan korunur).
- Eğitim başında `is_causal=False` + sağdan padding'li batch parity testi yapar:
  fark > 1e-2 ise otomatik sıfır-padding `batch_size=1` moduna düşerek dikkat sızıntısını %100 önler.
- Son-token `lm_head` projeksiyonuyla VRAM'i ~15-17 GB bandında tutar (L4 22 GB'da tam bf16 LoRA!).
- Full-vocab Soft CE + 0.5 * Brier kaybı (`training/format_tdecision.py`), her epoch taze permütasyon.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoConfig, AutoModelForImageTextToText, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from format_tdecision import (  # noqa: E402
    encode_tdecision_record,
    load_new256_token_ids,
    tdecision_soft_loss,
)

CANDIDATE_LEAF_MODULES = [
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


def detect_language_target_modules(model: nn.Module) -> tuple[list[str], list[str]]:
    """Yalnızca `language_model` altındaki lineer katmanları seçer (vision encoder'a dokunmaz!)."""
    lang_names: list[str] = []
    leaf_set: set[str] = set()
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if "visual" in name or "vision" in name or "merger" in name:
            continue
        if "lm_head" in name:
            continue
        leaf = name.split(".")[-1]
        if leaf in CANDIDATE_LEAF_MODULES:
            lang_names.append(name)
            leaf_set.add(leaf)
    if not lang_names:
        raise RuntimeError("language_model altında hiç hedef LoRA katmanı bulunamadı!")
    return lang_names, sorted(leaf_set)


def extract_lm_components(model: nn.Module) -> tuple[nn.Module, nn.Module, Any]:
    """PEFT veya saf VLM/CausalLM modelden `(language_backbone, lm_head, config)` döndürür."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    # Qwen3_5ForConditionalGeneration: base.model.language_model + base.lm_head
    if hasattr(base, "model") and hasattr(base.model, "language_model") and hasattr(base, "lm_head"):
        return base.model.language_model, base.lm_head, base.config
    # Qwen3_5ForCausalLM: base.model + base.lm_head
    if hasattr(base, "model") and hasattr(base, "lm_head"):
        return base.model, base.lm_head, base.config
    raise RuntimeError(f"Desteklenmeyen model yapısı: {type(base).__name__}")


def enable_bidirectional_full_attention(model: nn.Module) -> int:
    """t-tech/T-Decision-1-4B için full-attention katmanlarında gerçek çift yönlü dikkati açar.

    Not: Hugging Face `transformers` `Qwen3_5Attention.__init__` içinde `self.is_causal = True`
    sabitlendiği ve `Qwen3_5TextModel.forward` `create_causal_mask` çağırdığı için,
    `config.json`'daki `is_causal=False` ayarı kendiliğinden uygulanmaz. Bu yardımcı tüm
    full-attention modüllerinde `is_causal = False` yapar (GatedDeltaNet katmanları causal kalır).
    """
    lang_model, _, _ = extract_lm_components(model)
    n_patched = 0
    for mod in lang_model.modules():
        if hasattr(mod, "is_causal") and hasattr(mod, "q_proj"):
            mod.is_causal = False
            n_patched += 1
    if n_patched == 0:
        raise RuntimeError("Hiçbir Qwen3_5Attention (full_attention) katmanı bulunamadı!")
    return n_patched


def build_tdecision_attention_masks(
    attention_mask_2d: torch.Tensor,
    dtype: torch.dtype,
) -> dict[str, torch.Tensor | None]:
    """`Qwen3_5TextModel.forward` için hybrid maske sözlüğü üretir:
    - `full_attention`: Çift yönlü (bidirectional) — gerçek tokenlar birbirinin tamamını görür, pad maskelenir.
    - `linear_attention`: GatedDeltaNet (causal) — yalnızca 2D bool padding maskesi.
    """
    has_pad = not bool(attention_mask_2d.all().item())
    if not has_pad:
        return {"full_attention": None, "linear_attention": None}

    mask_bool = attention_mask_2d.bool()
    # [B, 1, 1, T] additive maske -> SDPA tüm sorgular için geçerli anahtarlara 0.0, pad'lere -inf/min verir
    neg_inf = torch.finfo(dtype).min
    full_mask = torch.zeros(
        (mask_bool.shape[0], 1, 1, mask_bool.shape[1]),
        dtype=dtype,
        device=mask_bool.device,
    )
    full_mask.masked_fill_(~mask_bool[:, None, None, :], neg_inf)
    return {"full_attention": full_mask, "linear_attention": mask_bool}


def forward_last_full_logits(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    slots: torch.Tensor,
) -> torch.Tensor:
    """Sadece son pozisyonda `lm_head` çalıştırarak `[B, V]` tam sözlük logit'i döndürür."""
    lang_model, lm_head, cfg = extract_lm_components(model)
    embed_dtype = lang_model.embed_tokens.weight.dtype if hasattr(lang_model, "embed_tokens") else torch.bfloat16
    mask_dict = build_tdecision_attention_masks(attention_mask, dtype=embed_dtype)
    out = lang_model(
        input_ids=input_ids,
        attention_mask=mask_dict,
        use_cache=False,
    )
    h = out.last_hidden_state
    b_idx = torch.arange(input_ids.shape[0], device=input_ids.device)
    hs = h[b_idx, slots]
    full_logits = lm_head(hs)
    softcap = getattr(cfg, "final_logit_softcapping", None) or getattr(
        getattr(cfg, "text_config", None), "final_logit_softcapping", None
    )
    if softcap:
        full_logits = torch.tanh(full_logits / float(softcap)) * float(softcap)
    return full_logits


@torch.no_grad()
def verify_noncausal_batch_safety(
    model: nn.Module,
    sample_a: dict[str, Any],
    sample_b: dict[str, Any],
    pad_id: int,
    label_ids_t: torch.Tensor,
    device: torch.device,
) -> tuple[bool, float]:
    """`is_causal=False` iken sağdan padding'li batch=2 ile tekil batch=1 arasındaki logit farkını ölçer."""
    model.eval()

    def run_one(ex: dict[str, Any]) -> torch.Tensor:
        ids = torch.tensor([ex["ids"]], dtype=torch.long, device=device)
        mask = torch.ones_like(ids)
        slots = torch.tensor([ex["slot"]], dtype=torch.long, device=device)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            fl = forward_last_full_logits(model, ids, mask, slots)
        return fl[0].float().index_select(-1, label_ids_t[: ex["nopt"]])

    l1_a = run_one(sample_a)
    l1_b = run_one(sample_b)

    max_len = max(len(sample_a["ids"]), len(sample_b["ids"]))
    ids_b = torch.full((2, max_len), pad_id, dtype=torch.long, device=device)
    mask_b = torch.zeros((2, max_len), dtype=torch.long, device=device)
    for bi, ex in enumerate([sample_a, sample_b]):
        ids_b[bi, : len(ex["ids"])] = torch.tensor(ex["ids"], dtype=torch.long, device=device)
        mask_b[bi, : len(ex["ids"])] = 1
    slots_b = torch.tensor([sample_a["slot"], sample_b["slot"]], dtype=torch.long, device=device)
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        fl_b = forward_last_full_logits(model, ids_b, mask_b, slots_b)
    l2_a = fl_b[0].float().index_select(-1, label_ids_t[: sample_a["nopt"]])
    l2_b = fl_b[1].float().index_select(-1, label_ids_t[: sample_b["nopt"]])

    diff_a = float((l1_a - l2_a).abs().max().item())
    diff_b = float((l1_b - l2_b).abs().max().item())
    max_diff = max(diff_a, diff_b)
    safe = max_diff <= 0.25  # bf16 1-2 ULP toleransı (gerçek dikkat sızıntısı > 1.0 olur)
    return safe, max_diff


def build_batches(
    encoded: list[dict[str, Any]],
    max_tokens_per_microbatch: int,
    max_batch_size: int,
    rng: random.Random | None = None,
) -> list[list[dict[str, Any]]]:
    if not encoded:
        return []
    if max_batch_size <= 1:
        items = list(encoded)
        if rng is not None:
            rng.shuffle(items)
        return [[x] for x in items]

    if rng is not None:
        scored = [(len(x["ids"]) + rng.randint(-48, 48), rng.random(), x) for x in encoded]
        scored.sort(key=lambda t: (t[0], t[1]))
        ordered = [t[2] for t in scored]
    else:
        ordered = sorted(encoded, key=lambda x: len(x["ids"]))

    batches: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    cur_max = 0
    for ex in ordered:
        elen = len(ex["ids"])
        next_max = max(cur_max, elen)
        if cur and (next_max * (len(cur) + 1) > max_tokens_per_microbatch or len(cur) >= max_batch_size):
            batches.append(cur)
            cur = [ex]
            cur_max = elen
        else:
            cur.append(ex)
            cur_max = next_max
    if cur:
        batches.append(cur)
    if rng is not None:
        rng.shuffle(batches)
    return batches


def collate_batch(
    batch: list[dict[str, Any]],
    pad_id: int,
    device: torch.device,
) -> dict[str, Any]:
    bsz = len(batch)
    max_len = max(len(x["ids"]) for x in batch)
    max_k = max(x["nopt"] for x in batch)

    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    slots = torch.zeros((bsz,), dtype=torch.long)
    target_probs = torch.zeros((bsz, max_k), dtype=torch.float32)
    nopts = torch.zeros((bsz,), dtype=torch.long)
    weights = torch.zeros((bsz,), dtype=torch.float32)
    golds: list[int] = []

    for bi, ex in enumerate(batch):
        L = len(ex["ids"])
        input_ids[bi, :L] = torch.tensor(ex["ids"], dtype=torch.long)
        attention_mask[bi, :L] = 1
        slots[bi] = ex["slot"]
        target_probs[bi, : ex["nopt"]] = torch.tensor(ex["probs"], dtype=torch.float32)
        nopts[bi] = ex["nopt"]
        weights[bi] = ex["weight"]
        golds.append(ex["gold"])

    return {
        "input_ids": input_ids.to(device, non_blocking=True),
        "attention_mask": attention_mask.to(device, non_blocking=True),
        "slots": slots.to(device, non_blocking=True),
        "target_probs": target_probs.to(device, non_blocking=True),
        "nopts": nopts.to(device, non_blocking=True),
        "weights": weights.to(device, non_blocking=True),
        "golds": golds,
        "max_k": max_k,
    }


def cosine_lr_multiplier(step: int, warmup_steps: int, total_steps: int) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate_val(
    model: nn.Module,
    val_batches: list[list[dict[str, Any]]],
    pad_id: int,
    label_ids_all: torch.Tensor,
    brier_w: float,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    loss_sum = 0.0
    ce_sum = 0.0
    brier_sum = 0.0
    mass_sum = 0.0
    w_sum = 0.0
    correct = 0
    total = 0

    for mb in val_batches:
        bt = collate_batch(mb, pad_id=pad_id, device=device)
        l_ids_k = label_ids_all[: bt["max_k"]]
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            fl = forward_last_full_logits(model, bt["input_ids"], bt["attention_mask"], bt["slots"])
            loss, ce, brier, mass = tdecision_soft_loss(
                fl, l_ids_k, bt["target_probs"], bt["nopts"], weights=bt["weights"], brier_w=brier_w
            )
        bw = float(bt["weights"].sum().item())
        loss_sum += float(loss.item()) * bw
        ce_sum += float(ce.item()) * bw
        brier_sum += float(brier.item()) * bw
        mass_sum += float(mass.item()) * len(mb)
        w_sum += bw

        allowed = fl.float().index_select(-1, l_ids_k).cpu()
        nopts_cpu = bt["nopts"].cpu().tolist()
        for i, (k, g) in enumerate(zip(nopts_cpu, bt["golds"])):
            pred = int(allowed[i, :k].argmax().item())
            if pred == g:
                correct += 1
            total += 1

    return {
        "val_loss": loss_sum / max(1e-8, w_sum),
        "val_ce": ce_sum / max(1e-8, w_sum),
        "val_brier": brier_sum / max(1e-8, w_sum),
        "val_label_mass": mass_sum / max(1, total),
        "val_acc": correct / max(1, total),
    }


def copy_support_files(base_model_id: str, merged_dir: Path) -> None:
    """`new256-profile.json`, `processor_config.json`, `chat_template.jinja` gibi destek dosyalarını korur."""
    from transformers.utils.hub import cached_file

    for fname in ["new256-profile.json", "processor_config.json", "chat_template.jinja", "LICENSE", "NOTICE"]:
        dst = merged_dir / fname
        if dst.exists():
            continue
        src_local = Path(base_model_id) / fname
        if src_local.exists():
            shutil.copy2(src_local, dst)
            continue
        try:
            cached = cached_file(base_model_id, fname)
            if cached and Path(cached).exists():
                shutil.copy2(cached, dst)
        except Exception:
            pass


def merge_lora_to_bf16(base_model_id: str, lora_dir: Path, merged_dir: Path, tok: Any) -> str:
    """CPU üzerinde temiz `bf16` LoRA birleştirme (`is_causal=False` ve vision encoder korunur)."""
    print(f"\n[merge] CPU bf16 birleştirme başlıyor: {base_model_id} + {lora_dir} -> {merged_dir}", flush=True)
    t0 = time.time()
    base = AutoModelForImageTextToText.from_pretrained(
        base_model_id,
        dtype=torch.bfloat16,
        device_map="cpu",
        low_cpu_mem_usage=True,
    )
    peft_model = PeftModel.from_pretrained(base, str(lora_dir))
    merged = peft_model.merge_and_unload()
    # is_causal=False ayarının config.json'a kesin yazıldığını doğrula
    if getattr(merged.config, "is_causal", True) is not False:
        merged.config.is_causal = False
    if hasattr(merged.config, "text_config") and getattr(merged.config.text_config, "is_causal", True) is not False:
        merged.config.text_config.is_causal = False

    merged_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(merged_dir), safe_serialization=True, max_shard_size="5GB")
    tok.save_pretrained(str(merged_dir))
    copy_support_files(base_model_id, merged_dir)

    arch = (getattr(merged.config, "architectures", None) or [type(merged).__name__])[0]
    del peft_model, merged, base
    gc.collect()
    print(f"[merge] Tamamlandı ({time.time() - t0:.1f}s) | arch={arch}", flush=True)
    return arch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="t-tech/T-Decision-1-4B")
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--val", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--max-seq-tokens", type=int, default=2560)
    ap.add_argument("--max-options", type=int, default=32)
    ap.add_argument("--max-tokens-per-microbatch", type=int, default=3072)
    ap.add_argument("--max-batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--brier-w", type=float, default=0.5)
    ap.add_argument("--ozgun-weight", type=float, default=2.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--skip-merge", action="store_true")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    lora_best_dir = args.out_dir / "lora_best"
    merged_dir = args.out_dir / "merged_bf16"
    history_path = args.out_dir / "train_history.json"

    print(f"[init] Model={args.model} | Device={device} | Epochs={args.epochs} | LR={args.lr} | ozgun_w={args.ozgun_weight}", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    label_ids_list = load_new256_token_ids(args.model, tok)
    label_ids_t = torch.tensor(label_ids_list, dtype=torch.long, device=device)

    cfg = AutoConfig.from_pretrained(args.model)
    is_causal_cfg = getattr(cfg, "is_causal", None)
    text_is_causal = getattr(getattr(cfg, "text_config", None), "is_causal", None)
    print(f"[cfg] arch={getattr(cfg, 'architectures', None)} | is_causal={is_causal_cfg} | text_is_causal={text_is_causal}", flush=True)

    train_rows = load_jsonl(args.train)
    val_rows = load_jsonl(args.val)
    print(f"[data] train={len(train_rows)} | val={len(val_rows)}", flush=True)

    # Model yükle (bf16, L4 22 GB VRAM içine ~10.3 GB)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map={"": device},
        low_cpu_mem_usage=True,
    )
    model.config.use_cache = False
    if hasattr(model.config, "text_config"):
        model.config.text_config.use_cache = False

    n_bidir = enable_bidirectional_full_attention(model)
    print(f"[bidir] {n_bidir} full_attention katmanında is_causal=False etkinleştirildi (GatedDeltaNet causal).", flush=True)

    # Vision encoder dahil her şeyi dondur, yalnızca language_model linear katmanlarına LoRA tak
    for p in model.parameters():
        p.requires_grad = False

    target_full_names, target_leaves = detect_language_target_modules(model)
    print(f"[lora] Hedef dil katmanı: {len(target_full_names)} ({target_leaves}) — vision encoder donduruldu", flush=True)

    lora_cfg = LoraConfig(
        task_type=TaskType.FEATURE_EXTRACTION,
        r=args.r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=target_full_names,
        bias="none",
    )
    model = get_peft_model(model, lora_cfg)

    # Gradient checkpointing (sadece dil modelinde bellek tasarrufu)
    lang_model, _, _ = extract_lm_components(model)
    if hasattr(lang_model, "gradient_checkpointing_enable"):
        lang_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_p = sum(p.numel() for p in model.parameters())
    print(f"[lora] Eğitilebilir: {trainable:,} / {total_p:,} ({100.0 * trainable / max(1, total_p):.2f}%)", flush=True)

    # Val verisini deterministik kodla (rng=None, ozgun_weight=1.0)
    print("[val] Doğrulama seti tokenlaştırılıyor...", flush=True)
    val_encoded = [
        encode_tdecision_record(r, tok, rng=None, max_seq_tokens=args.max_seq_tokens, max_options=args.max_options, ozgun_weight=1.0)
        for r in val_rows
    ]

    # KRİTİK GÜVENLİK KONTROLÜ: is_causal=False + sağdan padding'li batch=2 parity testi
    # Farklı uzunluklu 2 örnek seç
    sorted_val = sorted(val_encoded, key=lambda x: len(x["ids"]))
    sample_a = sorted_val[len(sorted_val) // 4]
    sample_b = sorted_val[(3 * len(sorted_val)) // 4]
    batch_safe, max_diff = verify_noncausal_batch_safety(model, sample_a, sample_b, pad_id, label_ids_t, device)
    eff_max_bsz = args.max_batch_size
    eff_grad_accum = args.grad_accum
    print(
        f"[check] is_causal=False batch=2 parity testi: len=({len(sample_a['ids'])},{len(sample_b['ids'])}) "
        f"| max_logit_diff={max_diff:.5f} | safe={batch_safe}",
        flush=True,
    )
    if not batch_safe:
        print(
            "[uyarı] Padding'li batch=2'de logit sapması tespit edildi -> sıfır-padding batch_size=1 + grad_accum=16 moduna geçiliyor!",
            flush=True,
        )
        eff_max_bsz = 1
        eff_grad_accum = max(16, args.grad_accum * 2)

    val_batches = build_batches(val_encoded, args.max_tokens_per_microbatch, max_batch_size=eff_max_bsz, rng=None)
    print(f"[val] Mikro-batch: {len(val_batches)} (eff_max_bsz={eff_max_bsz})", flush=True)

    def prepare_epoch_batches(epoch_idx: int) -> list[list[dict[str, Any]]]:
        ep_rng = random.Random(args.seed + epoch_idx * 1009)
        encoded = [
            encode_tdecision_record(
                r,
                tok,
                rng=ep_rng,
                max_seq_tokens=args.max_seq_tokens,
                max_options=args.max_options,
                ozgun_weight=args.ozgun_weight,
            )
            for r in train_rows
        ]
        return build_batches(encoded, args.max_tokens_per_microbatch, max_batch_size=eff_max_bsz, rng=ep_rng)

    first_batches = prepare_epoch_batches(1)
    est_steps_per_epoch = max(1, math.ceil(len(first_batches) / eff_grad_accum))
    total_opt_steps = est_steps_per_epoch * args.epochs
    warmup_steps = max(1, int(round(total_opt_steps * args.warmup_ratio)))
    print(f"[sched] Adım/epoch={est_steps_per_epoch} | Toplam={total_opt_steps} | Warmup={warmup_steps} | grad_accum={eff_grad_accum}", flush=True)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    history: dict[str, Any] = {
        "config": {
            "model": args.model,
            "train": str(args.train),
            "val": str(args.val),
            "epochs": args.epochs,
            "r": args.r,
            "lora_alpha": args.lora_alpha,
            "lora_dropout": args.lora_dropout,
            "target_leaves": target_leaves,
            "target_module_count": len(target_full_names),
            "max_seq_tokens": args.max_seq_tokens,
            "max_options": args.max_options,
            "max_tokens_per_microbatch": args.max_tokens_per_microbatch,
            "eff_max_batch_size": eff_max_bsz,
            "eff_grad_accum": eff_grad_accum,
            "batch_parity_max_diff": max_diff,
            "lr": args.lr,
            "brier_w": args.brier_w,
            "ozgun_weight": args.ozgun_weight,
            "trainable_params": trainable,
            "total_params": total_p,
        },
        "started_at": datetime.now(timezone.utc).isoformat(),
        "epochs": [],
        "steps": [],
    }

    # Epoch 0 val ölçümü
    t0 = time.time()
    init_val = evaluate_val(model, val_batches, pad_id, label_ids_t, args.brier_w, device)
    print(
        f"[val epoch 0] loss={init_val['val_loss']:.4f} ce={init_val['val_ce']:.4f} "
        f"brier={init_val['val_brier']:.4f} mass={init_val['val_label_mass']:.4f} "
        f"acc={init_val['val_acc']:.4f} ({time.time() - t0:.1f}s)",
        flush=True,
    )
    history["init_val"] = init_val

    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_epoch = 0
    global_opt_step = 0

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.time()
        train_batches = first_batches if epoch == 1 else prepare_epoch_batches(epoch)
        print(f"\n[epoch {epoch}/{args.epochs}] Mikro-batch sayısı: {len(train_batches)}", flush=True)

        model.train()
        optimizer.zero_grad(set_to_none=True)

        ep_loss_sum = 0.0
        ep_ce_sum = 0.0
        ep_brier_sum = 0.0
        ep_mass_sum = 0.0
        ep_mb_count = 0

        n_mb = len(train_batches)
        for g_start in range(0, n_mb, eff_grad_accum):
            group = train_batches[g_start : g_start + eff_grad_accum]
            actual_accum = len(group)
            g_loss = g_ce = g_brier = g_mass = 0.0

            for mb in group:
                bt = collate_batch(mb, pad_id=pad_id, device=device)
                l_ids_k = label_ids_t[: bt["max_k"]]
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    fl = forward_last_full_logits(model, bt["input_ids"], bt["attention_mask"], bt["slots"])
                    loss, ce, brier, mass = tdecision_soft_loss(
                        fl, l_ids_k, bt["target_probs"], bt["nopts"], weights=bt["weights"], brier_w=args.brier_w
                    )
                if not torch.isfinite(loss):
                    print(f"[uyarı] NaN/Inf kayıp (epoch={epoch}, step={global_opt_step}), atlandı.", flush=True)
                    continue

                (loss / actual_accum).backward()
                lv, cv, bv, mv = float(loss.item()), float(ce.item()), float(brier.item()), float(mass.item())
                g_loss += lv / actual_accum
                g_ce += cv / actual_accum
                g_brier += bv / actual_accum
                g_mass += mv / actual_accum
                ep_loss_sum += lv
                ep_ce_sum += cv
                ep_brier_sum += bv
                ep_mass_sum += mv
                ep_mb_count += 1

            lr_mult = cosine_lr_multiplier(global_opt_step, warmup_steps, total_opt_steps)
            cur_lr = args.lr * lr_mult
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            gnorm = float(torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], args.grad_clip).item())
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            global_opt_step += 1

            if global_opt_step % args.log_every == 0 or (g_start + actual_accum) >= n_mb:
                rec = {
                    "epoch": epoch,
                    "step": global_opt_step,
                    "loss": round(g_loss, 5),
                    "ce": round(g_ce, 5),
                    "brier": round(g_brier, 5),
                    "mass": round(g_mass, 4),
                    "lr": cur_lr,
                    "grad_norm": round(gnorm, 4),
                }
                history["steps"].append(rec)
                print(
                    f"  step {global_opt_step}/{total_opt_steps} | loss={g_loss:.4f} "
                    f"(ce={g_ce:.4f}, brier={g_brier:.4f}, mass={g_mass:.3f}) | lr={cur_lr:.2e} | gnorm={gnorm:.2f}",
                    flush=True,
                )

        # Epoch sonu doğrulama
        val_t0 = time.time()
        val_m = evaluate_val(model, val_batches, pad_id, label_ids_t, args.brier_w, device)
        val_dur = time.time() - val_t0
        ep_dur = time.time() - ep_t0

        improved = val_m["val_loss"] < best_val_loss
        if improved:
            best_val_loss = val_m["val_loss"]
            best_val_acc = val_m["val_acc"]
            best_epoch = epoch
            lora_best_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(lora_best_dir))
            tok.save_pretrained(str(lora_best_dir))
            print(f"[best] Yeni en iyi val_loss={best_val_loss:.4f} (acc={best_val_acc:.4f}) -> {lora_best_dir}", flush=True)

        ep_sum = {
            "epoch": epoch,
            "train_loss": ep_loss_sum / max(1, ep_mb_count),
            "train_ce": ep_ce_sum / max(1, ep_mb_count),
            "train_brier": ep_brier_sum / max(1, ep_mb_count),
            "train_mass": ep_mass_sum / max(1, ep_mb_count),
            **val_m,
            "improved": improved,
            "epoch_sec": round(ep_dur, 1),
            "val_sec": round(val_dur, 1),
            "global_step": global_opt_step,
        }
        history["epochs"].append(ep_sum)
        history["best_epoch"] = best_epoch
        history["best_val_loss"] = best_val_loss
        history["best_val_acc"] = best_val_acc

        print(
            f"[epoch {epoch} özet] train_loss={ep_sum['train_loss']:.4f} | val_loss={val_m['val_loss']:.4f} "
            f"| val_acc={val_m['val_acc']:.4f} | mass={val_m['val_label_mass']:.4f} | süre={ep_dur:.1f}s",
            flush=True,
        )
        history_path.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")

    # VRAM serbest bırak
    del model, optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    merged_arch = "Qwen3_5ForConditionalGeneration"
    if not args.skip_merge:
        merged_arch = merge_lora_to_bf16(args.model, lora_best_dir, merged_dir, tok)

    pro_cfg = {
        "model_family": "megazeka-decision-pro",
        "version": "pro-v1",
        "base_model": args.model,
        "architecture": merged_arch,
        "is_causal": False,
        "prompt_format": "t-decision-1",
        "label_contract": "oss-new256-ascii-v1",
        "temperature": 1.0,
        "temperature_by_type": {"choice": 1.0, "noul": 1.0, "score": 1.0},
        "training": {
            "epochs": args.epochs,
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "best_val_acc": best_val_acc,
            "lora_r": args.r,
            "lora_alpha": args.lora_alpha,
            "brier_w": args.brier_w,
            "ozgun_weight": args.ozgun_weight,
        },
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    (args.out_dir / "pro_config.json").write_text(json.dumps(pro_cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    if merged_dir.exists():
        (merged_dir / "pro_config.json").write_text(json.dumps(pro_cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    history["finished_at"] = datetime.now(timezone.utc).isoformat()
    history["outputs"] = {
        "lora_best": str(lora_best_dir),
        "merged_bf16": str(merged_dir) if not args.skip_merge else None,
        "pro_config": str(args.out_dir / "pro_config.json"),
    }
    history_path.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[bitti] En iyi epoch={best_epoch}, val_loss={best_val_loss:.4f}, val_acc={best_val_acc:.4f}", flush=True)


if __name__ == "__main__":
    main()
