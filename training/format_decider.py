"""Mapika/decider-2b (`plain` state-first) ile birebir uyumlu prompt, paketleme ve soft-label kayıp modülü.

Temel ilkeler:
- `Mapika/decider` (`decider/prompt.py` ve `decider/systemone.py`) ile aynı token yerleşimi:
  `Context:\n<state>\n\nQuestion[ k]: <q>\nOptions:\n(A) ...\n(B) ...\nAnswer[ k]: (`
- Seçenek karıştırma sırasında hedef soft olasılık vektörü (`decider_probs`) birebir aynı permütasyonla
  yeniden indekslenir (simetri / sıra değişmezliği eğitimi).
- `score` soruları hem `isolated_levels=True` (Mapika/decider-2b v12 varsayılanı: her düzey ayrı
  `Proposed answer: ...\nDoes the proposed answer fit?` evet/hayır satırı) hem de doğrudan liste
  biçiminde desteklenir.
- Kayıp fonksiyonu: Strictly proper scoring rules — Soft Cross-Entropy + Brier kaybı (NaN-güvenli).
"""

from __future__ import annotations

import json
import random
import re
import string
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

LETTERS = "ABCDEFGHIJ"
NARROW = len(LETTERS)
MAX_OPTIONS = 255
ANNOTATE_MIN = 8
ISOLATED_TEMPLATE = "{q}\nProposed answer: {level}\nDoes the proposed answer fit?"

_LABEL_CACHE: dict[int, tuple[list[str], list[int], list[int]]] = {}


def annotate_indices(x: Any, min_len: int = ANNOTATE_MIN) -> Any:
    """`decider/systemone.py` ile aynı: uzun JSON dizilerine `_index` yazar."""
    if isinstance(x, list):
        if len(x) >= min_len:
            return [
                ({"_index": i, **annotate_indices(v, min_len)} if isinstance(v, dict) else {"_index": i, "value": annotate_indices(v, min_len)})
                for i, v in enumerate(x)
            ]
        return [annotate_indices(v, min_len) for v in x]
    if isinstance(x, dict):
        return {k: annotate_indices(v, min_len) for k, v in x.items()}
    return x


def render_state(state: Any, state_format: str = "text", index_arrays: bool = True) -> str:
    """Ham belgeyi `decider.systemone.render_state` ile aynı biçime sokar."""
    if state_format == "json" and isinstance(state, str):
        try:
            parsed = json.loads(state)
            return json.dumps(annotate_indices(parsed) if index_arrays else parsed, ensure_ascii=False)
        except Exception:
            return state
    if isinstance(state, str):
        return state
    return json.dumps(annotate_indices(state) if index_arrays else state, ensure_ascii=False)


def strip_level_number(text: str) -> str:
    return re.sub(r"^\s*-?\d+\s*:\s*", "", text)


def label_table(tok: Any) -> tuple[list[str], list[int], list[int]]:
    """`decider/prompt.py` ile aynı 255 tek-token harf tablosu (A..Z, AA..)."""
    key = id(tok)
    if key not in _LABEL_CACHE:
        U = string.ascii_uppercase
        names = list(U) + [a + b for a in U for b in U]
        out: list[tuple[str, int]] = []
        for n in names:
            t = tok.encode(n, add_special_tokens=False)
            if len(t) == 1:
                out.append((n, t[0]))
            if len(out) == MAX_OPTIONS:
                break
        if len(out) < NARROW:
            raise ValueError(f"Tokenizer en az {NARROW} tek-token harf üretmedi (bulunan: {len(out)})")
        _LABEL_CACHE[key] = (
            [n for n, _ in out],
            [i for _, i in out],
            tok.encode("\n(", add_special_tokens=False),
        )
    return _LABEL_CACHE[key]


def letter_ids(tok: Any) -> list[int]:
    return label_table(tok)[1]


@dataclass
class PackedQuestion:
    text: str
    options: list[str]
    probs: list[float]
    qtype: str
    weight: float = 1.0
    rec_id: str = ""
    shuffle_options: bool = True


def record_to_questions(
    rec: dict[str, Any],
    score_mode: str = "isolated",
    rng: random.Random | None = None,
    disagreement_floor: float = 0.6,
) -> list[PackedQuestion]:
    """Bir JSONL karar kaydını 1 (veya isolated score için L) adet PackedQuestion'a dönüştürür."""
    qtype = rec["question_type"]
    dis = float(rec.get("disagreement", 0.0) or 0.0)
    weight = max(disagreement_floor, 1.0 - dis)
    rid = str(rec.get("id", ""))

    if qtype == "score":
        use_iso = score_mode == "isolated" or (score_mode == "both" and (rng is not None and rng.random() < 0.70))
        if use_iso:
            legend = rec.get("score_legend")
            if not legend:
                crit = rec.get("criteria")
                legend = list(crit) if isinstance(crit, list) else [strip_level_number(o) for o in rec["decider_options"]]
            probs = rec["decider_probs"]
            n_lvl = len(legend)
            out: list[PackedQuestion] = []
            for j, lvl in enumerate(legend):
                p_yes = min(1.0 - 1e-6, max(1e-6, float(probs[j])))
                q_text = ISOLATED_TEMPLATE.format(q=rec["instructions"], level=strip_level_number(str(lvl)))
                # Her düzey satırına 1/L ağırlık ver ki bir score sorusu toplamda 1 soru kadar ağır bassın
                out.append(
                    PackedQuestion(
                        text=q_text,
                        options=["no", "yes"],
                        probs=[1.0 - p_yes, p_yes],
                        qtype="score_iso",
                        weight=weight / max(1, n_lvl),
                        rec_id=f"{rid}#lvl{j}",
                        shuffle_options=True,
                    )
                )
            return out
        # Liste biçimi score
        return [
            PackedQuestion(
                text=rec["instructions"],
                options=list(rec["decider_options"]),
                probs=list(rec["decider_probs"]),
                qtype="score",
                weight=weight,
                rec_id=rid,
                shuffle_options=False,
            )
        ]

    # choice veya noul
    return [
        PackedQuestion(
            text=rec["instructions"],
            options=list(rec["decider_options"]),
            probs=list(rec["decider_probs"]),
            qtype=qtype,
            weight=weight,
            rec_id=rid,
            shuffle_options=True,
        )
    ]


def permute_question(q: PackedQuestion, rng: random.Random | None, max_options: int = MAX_OPTIONS) -> tuple[list[str], list[float], list[int]]:
    """Seçenekleri ve olasılıkları birebir aynı permütasyonla karıştırır (rng=None ise sırayı korur)."""
    k = len(q.options)
    if k != len(q.probs):
        raise ValueError(f"options ({k}) != probs ({len(q.probs)}) rec={q.rec_id}")
    order = list(range(k))
    if k > max_options:
        # En yüksek olasılıklı seçenekleri ve rastgele çeldiricileri koru
        ranked = sorted(order, key=lambda i: q.probs[i], reverse=True)
        forced = ranked[: max(2, min(4, max_options))]
        rest = [i for i in order if i not in forced]
        if rng is not None:
            keep = forced + rng.sample(rest, max_options - len(forced))
        else:
            keep = forced + rest[: max_options - len(forced)]
        order = keep

    if rng is not None and q.shuffle_options:
        rng.shuffle(order)

    new_opts = [q.options[i] for i in order]
    raw_p = [float(q.probs[i]) for i in order]
    s = sum(raw_p)
    new_probs = [p / s for p in raw_p] if s > 0 else [1.0 / len(order)] * len(order)
    return new_opts, new_probs, order


def pack_documents(
    rows: list[dict[str, Any]],
    max_qs_per_pack: int = 6,
    single_q_prob: float = 0.15,
    score_mode: str = "isolated",
    rng: random.Random | None = None,
) -> list[tuple[str, list[PackedQuestion]]]:
    """Aynı `document_id`'ye ait soruları tek bir ileri geçiş paketinde toplar."""
    by_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_doc[r["document_id"]].append(r)

    packs: list[tuple[str, list[PackedQuestion]]] = []
    doc_ids = sorted(by_doc.keys())
    if rng is not None:
        rng.shuffle(doc_ids)

    for did in doc_ids:
        doc_rows = list(by_doc[did])
        if rng is not None:
            rng.shuffle(doc_rows)
        state_str = render_state(doc_rows[0]["state"], doc_rows[0].get("state_format", "text"))

        cur: list[PackedQuestion] = []
        for r in doc_rows:
            pqs = record_to_questions(r, score_mode=score_mode, rng=rng)
            # Bazı tekil soruları ayrı paketle ki model tek sorulu ("Question: ... Answer: (") biçimini de görsün
            if rng is not None and len(pqs) == 1 and rng.random() < single_q_prob:
                packs.append((state_str, pqs))
                continue
            if cur and len(cur) + len(pqs) > max_qs_per_pack:
                packs.append((state_str, cur))
                cur = []
            cur.extend(pqs)
        if cur:
            packs.append((state_str, cur))

    if rng is not None:
        rng.shuffle(packs)
    return packs


def encode_pack(
    state_str: str,
    questions: list[PackedQuestion],
    tok: Any,
    rng: random.Random | None = None,
    max_ctx_tokens: int = 2048,
    max_options: int = MAX_OPTIONS,
) -> dict[str, Any]:
    """Tek bir `(state, questions)` paketini `Mapika/decider-2b` (`plain` state-first) token dizisine çevirir."""
    ctx_ids = tok.encode("Context:\n" + state_str, add_special_tokens=False)[:max_ctx_tokens]
    ids = list(ctx_ids)
    multi = len(questions) > 1

    slots: list[int] = []
    probs_list: list[list[float]] = []
    golds: list[int] = []
    nopts: list[int] = []
    weights: list[float] = []
    qtypes: list[str] = []
    perms: list[list[int]] = []
    rec_ids: list[str] = []

    for k, q in enumerate(questions):
        opts, probs, perm = permute_question(q, rng=rng, max_options=max_options)
        head = f"\n\nQuestion{' ' + str(k + 1) if multi else ''}: {q.text}\nOptions:"
        tail = f"\nAnswer{' ' + str(k + 1) if multi else ''}: ("

        if len(opts) <= NARROW:
            lines = [head] + [f"\n({LETTERS[j]}) {opt}" for j, opt in enumerate(opts)] + [tail]
            piece = tok.encode("".join(lines), add_special_tokens=False)
        else:
            _, lab_ids, open_ids = label_table(tok)
            piece = tok.encode(head, add_special_tokens=False)
            for j, opt in enumerate(opts):
                piece += open_ids + [lab_ids[j]] + tok.encode(f") {opt}", add_special_tokens=False)
            piece += tok.encode(tail, add_special_tokens=False)

        ids.extend(piece)
        slots.append(len(ids) - 1)
        probs_list.append(probs)
        golds.append(max(range(len(probs)), key=probs.__getitem__))
        nopts.append(len(opts))
        weights.append(q.weight)
        qtypes.append(q.qtype)
        perms.append(perm)
        rec_ids.append(q.rec_id)

    return {
        "ids": ids,
        "slots": slots,
        "probs": probs_list,
        "golds": golds,
        "nopts": nopts,
        "weights": weights,
        "qtypes": qtypes,
        "perms": perms,
        "rec_ids": rec_ids,
    }


def soft_decision_loss(logits: Any, target_probs: Any, nopts: Any, weights: Any | None = None, brier_w: float = 0.25) -> tuple[Any, Any, Any]:
    """NaN-güvenli Soft Cross-Entropy + Brier kalibrasyon kaybı.

    Args:
        logits: [N, K] float tensor (geçersiz seçenekler -inf olabilir veya maskelenir)
        target_probs: [N, K] float tensor (geçerli seçeneklerde toplamı 1, gerisi 0)
        nopts: [N] long tensor (her sorunun gerçek seçenek sayısı)
        weights: [N] float tensor (opsiyonel satır ağırlıkları)
        brier_w: Brier kaybı ağırlığı
    """
    import torch
    import torch.nn.functional as F

    K = logits.shape[1]
    ar = torch.arange(K, device=logits.device)[None, :]
    valid = ar < nopts[:, None]

    masked_logits = logits.float().masked_fill(~valid, float("-inf"))
    log_p = F.log_softmax(masked_logits, dim=-1)
    p = torch.softmax(masked_logits, dim=-1)

    # 0 * (-inf) = NaN tuzağını engelle
    log_p_safe = torch.where(valid, log_p, torch.zeros_like(log_p))
    p_safe = torch.where(valid, p, torch.zeros_like(p))
    t_safe = torch.where(valid, target_probs.float(), torch.zeros_like(target_probs.float()))

    ce_per = -(t_safe * log_p_safe).sum(dim=-1)
    brier_per = ((p_safe - t_safe) ** 2).sum(dim=-1)

    if weights is None:
        w = torch.ones_like(ce_per)
    else:
        w = weights.float()
    w_sum = w.sum().clamp_min(1e-8)

    ce = (w * ce_per).sum() / w_sum
    brier = (w * brier_per).sum() / w_sum
    total = ce + brier_w * brier
    return total, ce.detach(), brier.detach()
