"""Megazeka-Decision Pro v1 (t-tech/T-Decision-1-4B) format, veri ve kayıp birim testleri."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest
import torch

from training.format_tdecision import (
    NEW256_LABELS,
    build_user_content,
    compact_json,
    extract_tdecision_options,
    permute_options,
    render_chat_prompt,
    tdecision_soft_loss,
)

ROOT = Path(__file__).resolve().parents[1]


def test_new256_labels_count_and_unique():
    assert len(NEW256_LABELS) == 256
    assert len(set(NEW256_LABELS)) == 256
    assert NEW256_LABELS[0] == "A"
    assert NEW256_LABELS[25] == "Z"
    assert NEW256_LABELS[26] == "AA"
    assert NEW256_LABELS[-1] == "JU"


def test_user_content_matches_tdecision_adapter():
    content = build_user_content("Merhaba dünya", "İade var mı?", ["Hayır", "Evet"])
    expected = (
        "Decide using the state below. Return only the label of the best option.\n"
        'State:\n"Merhaba dünya"\n'
        "Question:\nİade var mı?\n"
        "Options:\nA: Hayır\nB: Evet"
    )
    assert content == expected
    prompt = render_chat_prompt(content, tok=None)
    assert prompt.startswith("<|im_start|>user\nDecide using the state below.")
    assert prompt.endswith("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_noul_choice_score_extraction_and_permutation():
    noul_rec = {
        "id": "t1",
        "question_type": "noul",
        "criteria": {"false": "Hayır, güvenli", "true": "Evet, saldırı"},
        "decider_options": ["no: Hayır, güvenli", "yes: Evet, saldırı"],
        "decider_probs": [0.05, 0.95],
    }
    opts, probs, shuf = extract_tdecision_options(noul_rec)
    assert opts == ["Hayır, güvenli", "Evet, saldırı"]
    assert probs == [0.05, 0.95]
    assert shuf is True

    # Permütasyon olasılık-seçenek eşleşmesini korumalı
    rng = random.Random(7)
    seen_flipped = False
    for _ in range(10):
        po, pp, _ = permute_options(opts, probs, shuf, rng=rng)
        if po[0] == "Evet, saldırı":
            assert pp[0] == pytest.approx(0.95)
            assert pp[1] == pytest.approx(0.05)
            seen_flipped = True
    assert seen_flipped

    score_rec = {
        "id": "t2",
        "question_type": "score",
        "criteria": ["0 - Düşük", "1 - Orta", "2 - Yüksek"],
        "score_legend": ["0 - Düşük", "1 - Orta", "2 - Yüksek"],
        "decider_options": ["0: 0 - Düşük", "1: 1 - Orta", "2: 2 - Yüksek"],
        "decider_probs": [0.1, 0.2, 0.7],
    }
    so, sp, sshuf = extract_tdecision_options(score_rec)
    assert so == ["0 - Düşük", "1 - Orta", "2 - Yüksek"]
    assert sshuf is False
    po2, pp2, _ = permute_options(so, sp, sshuf, rng=random.Random(1))
    assert po2 == so and pp2 == pytest.approx(sp)


def test_tdecision_soft_loss_nan_safe_and_grad():
    torch.manual_seed(0)
    full_logits = torch.randn(3, 100, requires_grad=True)
    label_ids = torch.tensor([10, 11, 12, 13], dtype=torch.long)
    target = torch.tensor(
        [
            [0.9, 0.1, 0.0, 0.0],
            [0.1, 0.2, 0.7, 0.0],
            [0.05, 0.15, 0.3, 0.5],
        ],
        dtype=torch.float32,
    )
    nopts = torch.tensor([2, 3, 4], dtype=torch.long)
    weights = torch.tensor([1.0, 2.5, 1.0], dtype=torch.float32)

    total, ce, brier, mass = tdecision_soft_loss(full_logits, label_ids, target, nopts, weights=weights, brier_w=0.5)
    assert torch.isfinite(total)
    assert torch.isfinite(ce)
    assert torch.isfinite(brier)
    assert 0.0 <= float(mass) <= 1.0
    total.backward()
    assert full_logits.grad is not None
    assert torch.isfinite(full_logits.grad).all()


def test_all_pro_datasets_parse_cleanly():
    required_files = [
        ROOT / "data/ozgun/ozgun_pro_train.jsonl",
        ROOT / "eval/kor_test.jsonl",
        ROOT / "eval/simetri_test.jsonl",
    ]
    optional_files = [
        ROOT / "data/processed_pro/train_pro_all_clean.jsonl",
        ROOT / "data/processed_pro/val.jsonl",
        ROOT / "data/processed_pro/test_in.jsonl",
    ]
    for path in required_files:
        assert path.exists(), f"Eksik veri dosyası: {path}"
    files = required_files + [p for p in optional_files if p.exists()]
    for path in files:
        n = 0
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                opts, probs, _ = extract_tdecision_options(rec)
                assert 2 <= len(opts) <= 256
                assert abs(sum(probs) - 1.0) < 1e-3
                assert isinstance(compact_json(rec["state"]), str)
                n += 1
        assert n > 0


def test_karar_pro_config_fallback(tmp_path):
    from src.megazeka_decision.karar_pro import load_pro_config

    cfg = load_pro_config(tmp_path)
    assert cfg["temperature"] == 1.0
    (tmp_path / "pro_config.json").write_text(
        json.dumps({"temperature": 1.05551, "temperature_by_type": {"choice": 1.05551}}),
        encoding="utf-8",
    )
    loaded = load_pro_config(tmp_path)
    assert loaded["temperature"] == 1.05551
