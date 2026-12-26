"""t-tech/T-Decision-1-4B ile birebir uyumlu prompt, etiket haritası ve soft-label kayıp modülü.

Tasarım ilkeleri (t-tech/T-Decision-1-4B `src/tdecision_adapter.py` ve `tdecision_systemone.jinja` ile bayt uyumlu):
- `State:` her zaman kompakt JSON (`json.dumps(..., ensure_ascii=False, sort_keys=True, separators=(",", ":"))`)
  olarak yazılır (metin state JSON string olarak tırnaklı, dict/list state kompakt JSON nesnesi olarak).
- Prompt gövdesi:
    Decide using the state below. Return only the label of the best option.
    State:
    <compact_json_state>
    Question:
    <instructions>
    Options:
    A: <opt_0>
    B: <opt_1>
    ...
  ve Qwen3.5 sohbet şablonu (`add_generation_prompt=True, enable_thinking=False`) ile sarılır:
    `<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`
- Seçenek biçimi:
  * `noul`: index 0 = false (`criteria["false"]` veya `"False"`), index 1 = true (`criteria["true"]` veya `"True"`).
    Eğitimde `rng` verilince karıştırılır (sıra değişmezliği), değerlendirmede `[false, true]` sabit kalır.
  * `choice`: `criteria` sözlüğünün açıklamaları (`value` boşsa anahtar adı). Eğitimde permütasyonla karıştırılır.
  * `score`: `score_legend` veya `criteria` listesi sırayla (`0..L-1`). Tek ileri geçişte tüm düzeyler puanlanır;
    sıralı ölçek olduğu için karıştırılmaz.
- Kayıp fonksiyonu (`tdecision_soft_loss`):
  T-Decision-1'in kendi eğitim hedefinin soft-label genellemesi:
  * `L_ce`: Tüm sözlük (`vocab_size=248320`) üstünden `log_softmax` ile izinli şık tokenları için Soft Cross-Entropy
    (hem doğru dağılımı öğretir hem `x_label_mass ≈ 1.0` kalmasını garantiler).
  * `L_brier`: İzinli şıklar üstünden `softmax` ile Brier kalibrasyon kaybı.
  * `L = L_ce + brier_w * L_brier` (varsayılan `brier_w = 0.5`).
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any

# t-tech/T-Decision-1-4B oss-new256-ascii-v1 etiket listesi (256 tek-token harf)
NEW256_LABELS: tuple[str, ...] = tuple(
    """
A B C D E F G H I J K L M N O P Q R S T U V W X Y Z AA AB AC AD AE AF AG AH AI AJ AK AL AM AN
AO AP AQ AR AS AT AU AV AW AX AY AZ BA BB BC BD BE BF BG BH BI BJ BK BL BM BN BO BP BR BS BT
BU BV BW BX BY CA CB CC CD CE CF CG CH CI CK CL CM CN CO CP CR CS CT CU CV CW CX CY DA DB DC
DD DE DF DG DH DI DJ DK DL DM DN DO DP DR DS DT DU DV DW DX DY EA EB EC ED EE EF EG EH EI EK
EL EM EN EO EP EQ ER ES ET EU EV EW EX EZ FA FB FC FD FE FF FG FH FI FK FL FM FN FO FP FR FS
FT FU FW FX FY GA GB GC GD GE GF GG GH GI GL GM GN GO GP GR GS GT GU GV GW GX GY HA HB HC HD
HE HF HG HH HI HK HL HM HN HO HP HQ HR HS HT HU HV HW HX HY HZ IA IB IC ID IE IF IG IH II IJ
IK IL IM IN IO IP IQ IR IS IT IU IV IW IX IZ JA JB JC JD JE JI JJ JK JM JO JP JR JS JT JU
""".split()
)

MAX_OPTIONS = len(NEW256_LABELS)


def compact_json(value: Any) -> str:
    """`tdecision_adapter.py` `_json()` ve `tdecision_systemone.jinja` `compact()` ile birebir aynı."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def parse_state_value(state: Any, state_format: str = "text") -> Any:
    """Kayıttaki `state` alanını orijinal Python değerine (str veya JSON dict/list) çevirir."""
    if state_format == "json" and isinstance(state, str):
        try:
            return json.loads(state)
        except Exception:
            return state
    return state


def strip_level_prefix(text: str) -> str:
    return re.sub(r"^\s*-?\d+\s*:\s*", "", text)


def extract_tdecision_options(rec: dict[str, Any]) -> tuple[list[str], list[float], bool]:
    """Standart Megazeka-Decision JSONL kaydından `(option_texts, probs, shuffleable)` üretir.

    Not:
    - `noul`: `decider_probs` zaten `[p_false, p_true]` sırasındadır.
    - `choice`: `criteria` dict'indeki açıklama metinleri (boşsa anahtar) kullanılır; `decider_options` yedeği vardır.
    - `score`: `score_legend` veya `criteria` listesi sırayla kullanılır.
    """
    qtype = rec["question_type"]
    probs = [float(p) for p in rec["decider_probs"]]
    criteria = rec.get("criteria")

    if qtype == "noul":
        if isinstance(criteria, dict):
            f_val = criteria.get("false")
            t_val = criteria.get("true")
            f_txt = "False" if f_val in (None, "") else (f_val if isinstance(f_val, str) else compact_json(f_val))
            t_txt = "True" if t_val in (None, "") else (t_val if isinstance(t_val, str) else compact_json(t_val))
            opts = [f_txt, t_txt]
        else:
            opts = ["False", "True"]
        if len(probs) != 2:
            raise ValueError(f"noul 2 olasılık bekler, gelen={len(probs)} id={rec.get('id')}")
        return opts, probs, True

    if qtype == "choice":
        if isinstance(criteria, dict) and len(criteria) == len(probs):
            opts = []
            for k, v in criteria.items():
                if v in (None, ""):
                    opts.append(str(k))
                elif isinstance(v, str):
                    opts.append(v)
                else:
                    opts.append(compact_json(v))
        else:
            opts = [str(o) for o in rec["decider_options"]]
        if len(opts) != len(probs):
            raise ValueError(f"choice options ({len(opts)}) != probs ({len(probs)}) id={rec.get('id')}")
        return opts, probs, True

    if qtype == "score":
        legend = rec.get("score_legend")
        if isinstance(legend, list) and len(legend) == len(probs):
            opts = [str(x) for x in legend]
        elif isinstance(criteria, list) and len(criteria) == len(probs):
            opts = [str(x) if isinstance(x, str) else compact_json(x) for x in criteria]
        elif isinstance(criteria, dict) and len(criteria) == len(probs):
            keys = sorted(criteria.keys(), key=float)
            opts = [str(criteria[k]) if isinstance(criteria[k], str) else compact_json(criteria[k]) for k in keys]
        else:
            opts = [strip_level_prefix(str(o)) for o in rec["decider_options"]]
        if len(opts) != len(probs):
            raise ValueError(f"score options ({len(opts)}) != probs ({len(probs)}) id={rec.get('id')}")
        return opts, probs, False

    raise ValueError(f"Bilinmeyen question_type: {qtype}")


def permute_options(
    opts: list[str],
    probs: list[float],
    shuffleable: bool,
    rng: random.Random | None = None,
    max_options: int = MAX_OPTIONS,
) -> tuple[list[str], list[float], list[int]]:
    """Seçenekleri ve olasılıkları birebir aynı permütasyonla karıştırır veya kısaltır."""
    k = len(opts)
    order = list(range(k))
    if k > max_options:
        ranked = sorted(order, key=lambda i: probs[i], reverse=True)
        forced = ranked[: max(2, min(4, max_options))]
        rest = [i for i in order if i not in forced]
        if rng is not None:
            order = forced + rng.sample(rest, max_options - len(forced))
        else:
            order = forced + rest[: max_options - len(forced)]

    if rng is not None and shuffleable:
        rng.shuffle(order)

    new_opts = [opts[i] for i in order]
    raw_p = [max(0.0, float(probs[i])) for i in order]
    s = sum(raw_p)
    new_probs = [p / s for p in raw_p] if s > 0 else [1.0 / len(order)] * len(order)
    return new_opts, new_probs, order


def build_user_content(state_val: Any, instructions: Any, opts: list[str]) -> str:
    """`tdecision_adapter.py` ile birebir aynı kullanıcı mesajı içeriği."""
    state_json = compact_json(state_val)
    ins_str = instructions if isinstance(instructions, str) else (compact_json(instructions) if instructions else "")
    codes = NEW256_LABELS[: len(opts)]
    opt_lines = "\n".join(f"{code}: {opt}" for code, opt in zip(codes, opts))
    return (
        "Decide using the state below. Return only the label of the best option.\n"
        f"State:\n{state_json}\n"
        f"Question:\n{ins_str}\n"
        f"Options:\n{opt_lines}"
    )


def render_chat_prompt(user_content: str, tok: Any | None = None) -> str:
    """Qwen3.5 chat template (`enable_thinking=False`) ile birebir aynı istem dizesini döndürür."""
    if tok is not None and hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
        return tok.apply_chat_template(
            [{"role": "user", "content": user_content}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    return (
        "<|im_start|>user\n"
        f"{user_content}"
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
        "<think>\n\n</think>\n\n"
    )


def load_new256_token_ids(model_path_or_id: str | Path, tok: Any) -> list[int]:
    """Checkpoint'teki `new256-profile.json` dosyasını okur ve tokenizer ile doğrular."""
    profile_path: Path | None = None
    p = Path(model_path_or_id)
    if p.is_dir() and (p / "new256-profile.json").exists():
        profile_path = p / "new256-profile.json"
    else:
        try:
            from transformers.utils.hub import cached_file

            found = cached_file(str(model_path_or_id), "new256-profile.json")
            if found:
                profile_path = Path(found)
        except Exception:
            profile_path = None

    if profile_path is not None and profile_path.exists():
        profile = json.loads(profile_path.read_text(encoding="utf-8"))
        token_ids = [int(x) for x in profile["token_ids"]]
        if len(token_ids) != len(NEW256_LABELS):
            raise ValueError(f"new256-profile.json uzunluk hatası: {len(token_ids)} != {len(NEW256_LABELS)}")
        # İlk 26 harfi tokenizer ile doğrula
        base_prompt = render_chat_prompt("State:\n\"x\"\nQuestion:\nq\nOptions:\nA: a\nB: b", tok)
        base_ids = tok.encode(base_prompt, add_special_tokens=False)
        for i in range(26):
            ext = tok.encode(base_prompt + NEW256_LABELS[i], add_special_tokens=False)
            if ext[:-1] != base_ids or ext[-1] != token_ids[i]:
                raise ValueError(f"New256 token uyuşmazlığı: {NEW256_LABELS[i]} beklenen={token_ids[i]} gelen={ext[-1]}")
        return token_ids

    # Yedek: tokenizer'dan doğrudan hesapla
    base_prompt = render_chat_prompt("State:\n\"x\"\nQuestion:\nq\nOptions:\nA: a\nB: b", tok)
    base_ids = tok.encode(base_prompt, add_special_tokens=False)
    out: list[int] = []
    for code in NEW256_LABELS:
        ext = tok.encode(base_prompt + code, add_special_tokens=False)
        if len(ext) != len(base_ids) + 1 or ext[:-1] != base_ids:
            raise ValueError(f"Tokenizer {code} etiketini tek token yapmadı")
        out.append(int(ext[-1]))
    return out


def truncate_state_to_budget(
    state_val: Any,
    instructions: Any,
    opts: list[str],
    tok: Any,
    max_seq_tokens: int,
) -> list[int]:
    """Toplam dizi uzunluğu `max_seq_tokens`'ı aşarsa yalnızca `state` kısmını kırpar, soru+seçenekleri korur."""
    content = build_user_content(state_val, instructions, opts)
    prompt = render_chat_prompt(content, tok)
    ids = tok.encode(prompt, add_special_tokens=False)
    if len(ids) <= max_seq_tokens:
        return ids

    # Sadece state metnini (JSON serileştirilmiş veya ham str) bütçeye sığacak kadar kısalt
    empty_content = build_user_content("", instructions, opts)
    overhead = len(tok.encode(render_chat_prompt(empty_content, tok), add_special_tokens=False))
    avail_state_tokens = max(64, max_seq_tokens - overhead - 16)

    raw_state_str = state_val if isinstance(state_val, str) else compact_json(state_val)
    st_ids = tok.encode(raw_state_str, add_special_tokens=False)
    if len(st_ids) > avail_state_tokens:
        # Baş + son koruyarak kırp (kritik bilgiler genelde başta veya sonda olur)
        head_n = int(avail_state_tokens * 0.75)
        tail_n = max(16, avail_state_tokens - head_n - 8)
        clipped = (
            tok.decode(st_ids[:head_n], skip_special_tokens=True)
            + "\n...\n"
            + tok.decode(st_ids[-tail_n:], skip_special_tokens=True)
        )
    else:
        clipped = raw_state_str

    content2 = build_user_content(clipped, instructions, opts)
    ids2 = tok.encode(render_chat_prompt(content2, tok), add_special_tokens=False)
    if len(ids2) > max_seq_tokens:
        # Çok nadir taşmada metni sondan bir kez daha daralt
        excess = len(ids2) - max_seq_tokens + 16
        shorter = clipped[: max(128, len(clipped) - excess * 4)]
        ids2 = tok.encode(render_chat_prompt(build_user_content(shorter, instructions, opts), tok), add_special_tokens=False)
    return ids2[:max_seq_tokens]


def encode_tdecision_record(
    rec: dict[str, Any],
    tok: Any,
    rng: random.Random | None = None,
    max_seq_tokens: int = 2560,
    max_options: int = 32,
    disagreement_floor: float = 0.6,
    ozgun_weight: float = 1.0,
) -> dict[str, Any]:
    """Tek bir JSONL kaydını T-Decision-1 token dizisine ve eğitim hedeflerine çevirir."""
    opts_raw, probs_raw, shuffleable = extract_tdecision_options(rec)
    opts, probs, perm = permute_options(opts_raw, probs_raw, shuffleable=shuffleable, rng=rng, max_options=max_options)

    state_val = parse_state_value(rec["state"], rec.get("state_format", "text"))
    ids = truncate_state_to_budget(state_val, rec["instructions"], opts, tok, max_seq_tokens=max_seq_tokens)

    dis = float(rec.get("disagreement", 0.0) or 0.0)
    weight = max(disagreement_floor, 1.0 - dis)
    if ozgun_weight != 1.0 and rec.get("state_source") == "megazeka_original":
        weight *= float(ozgun_weight)

    return {
        "ids": ids,
        "slot": len(ids) - 1,
        "probs": probs,
        "gold": max(range(len(probs)), key=probs.__getitem__),
        "nopt": len(opts),
        "weight": weight,
        "qtype": rec["question_type"],
        "skill": str(rec.get("skill", "general")),
        "perm": perm,
        "rec_id": str(rec.get("id", "")),
    }


def tdecision_soft_loss(
    full_vocab_logits: Any,
    label_token_ids: Any,
    target_probs: Any,
    nopts: Any,
    weights: Any | None = None,
    brier_w: float = 0.5,
) -> tuple[Any, Any, Any, Any]:
    """T-Decision-1 soft-label kayıp fonksiyonu: Full-vocab Soft CE + Allowed-options Brier.

    Args:
        full_vocab_logits: [N, V] float/bf16 tensor (yalnızca son pozisyon logit'leri)
        label_token_ids: [K] long tensor (New256 ilk K etiketinin token ID'leri)
        target_probs: [N, K] float tensor (geçerli şıklarda toplamı 1, gerisi 0)
        nopts: [N] long tensor (her sorunun gerçek şık sayısı)
        weights: [N] float tensor (opsiyonel satır ağırlıkları)
        brier_w: Brier ağırlığı (T-Decision-1 makalesi varsayılanı: 0.5)
    Returns:
        (total_loss, ce_detached, brier_detached, mean_label_mass_detached)
    """
    import torch
    import torch.nn.functional as F

    logits_f32 = full_vocab_logits.float()
    K = int(label_token_ids.shape[0])
    ar = torch.arange(K, device=logits_f32.device)[None, :]
    valid = ar < nopts[:, None]

    # 1) Full-vocab log_softmax -> izinli şıkların tam-sözlük log olasılıkları (label mass korunur!)
    log_p_vocab = F.log_softmax(logits_f32, dim=-1)
    log_p_allowed_vocab = log_p_vocab.index_select(-1, label_token_ids)
    log_p_safe = torch.where(valid, log_p_allowed_vocab, torch.zeros_like(log_p_allowed_vocab))
    t_safe = torch.where(valid, target_probs.float(), torch.zeros_like(target_probs.float()))
    ce_per = -(t_safe * log_p_safe).sum(dim=-1)

    # İzleme: izinli şıkların tam sözlük içindeki toplam olasılık kütlesi (x_label_mass)
    with torch.no_grad():
        mass_terms = torch.where(valid, torch.exp(log_p_allowed_vocab.clamp(min=-40.0)), torch.zeros_like(log_p_allowed_vocab))
        mean_label_mass = mass_terms.sum(dim=-1).mean()

    # 2) İzinli şıklar üstünden normalize softmax -> Brier kalibrasyon kaybı
    allowed_logits = logits_f32.index_select(-1, label_token_ids)
    masked_allowed = allowed_logits.masked_fill(~valid, float("-inf"))
    p_allowed = torch.softmax(masked_allowed, dim=-1)
    p_safe = torch.where(valid, p_allowed, torch.zeros_like(p_allowed))
    brier_per = ((p_safe - t_safe) ** 2).sum(dim=-1)

    w = torch.ones_like(ce_per) if weights is None else weights.float()
    w_sum = w.sum().clamp_min(1e-8)

    ce = (w * ce_per).sum() / w_sum
    brier = (w * brier_per).sum() / w_sum
    total = ce + brier_w * brier
    return total, ce.detach(), brier.detach(), mean_label_mass.detach()
