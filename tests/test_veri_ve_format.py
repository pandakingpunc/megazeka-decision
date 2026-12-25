"""Veri bütünlüğü, lisans/sızıntı garantileri ve `training/format_decider.py` birim testleri."""

from __future__ import annotations

import json
import math
import random
import re
import string
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training import format_decider as fd

DATA_PROCESSED = ROOT / "data" / "processed"
EVAL_DIR = ROOT / "eval"

ALL_JSONL_PATHS = {
    "train_all_clean": DATA_PROCESSED / "train_all_clean.jsonl",
    "train_strict_cc": DATA_PROCESSED / "train_strict_cc.jsonl",
    "val": DATA_PROCESSED / "val.jsonl",
    "test_in": DATA_PROCESSED / "test_in.jsonl",
    "kor_test": EVAL_DIR / "kor_test.jsonl",
    "simetri_test": EVAL_DIR / "simetri_test.jsonl",
}


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    assert path.exists(), f"Beklenen dosya bulunamadı: {path}"
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


@pytest.fixture(scope="module")
def splits() -> dict[str, list[dict[str, Any]]]:
    return {name: _load_jsonl(path) for name, path in ALL_JSONL_PATHS.items()}


class FakeTokenizer:
    """Hafif sahte tokenizer: A..Z ve AA..ZZ tek token, geri kalanı karakter/boşluk bazlı."""

    def __init__(self) -> None:
        self._tok2id: dict[str, int] = {}
        self._id2tok: list[str] = []
        upper = string.ascii_uppercase
        for name in list(upper) + [a + b for a in upper for b in upper]:
            self._add(name)
        self._add("\n(")
        self._add("\n")
        self._add("(")
        self._add(")")
        self._add(" ")

    def _add(self, tok: str) -> int:
        if tok not in self._tok2id:
            self._tok2id[tok] = len(self._id2tok)
            self._id2tok.append(tok)
        return self._tok2id[tok]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in self._tok2id:
            return [self._tok2id[text]]
        # Kelime/boşluk/özel karakter parçalarına böl; "(" sonda her zaman ayrı tek token olsun
        pieces = re.findall(r"\n\(|\r\n|\n|\s+|[A-Za-z0-9_]+|.", text)
        ids: list[int] = []
        for p in pieces:
            if p == "\n(" and len(pieces) > 1:
                ids.append(self._add("\n"))
                ids.append(self._add("("))
            else:
                ids.append(self._add(p))
        return ids

    def decode(self, ids: list[int]) -> str:
        return "".join(self._id2tok[i] for i in ids)


def test_no_cc_by_sa_or_forumsohbetleri_anywhere(splits: dict[str, list[dict[str, Any]]]) -> None:
    for name, rows in splits.items():
        bad = [
            r.get("id")
            for r in rows
            if r.get("source_license") == "CC-BY-SA-4.0"
            or r.get("license_tier") == "excluded_bysa"
            or "forumsohbetleri" in str(r.get("state_source", "")).lower()
        ]
        assert not bad, f"{name} içinde yasaklı CC-BY-SA-4.0 / ForumSohbetleri kaydı bulundu: {bad[:5]}"


def test_train_strict_cc_has_no_odc_or_fineweb(splits: dict[str, list[dict[str, Any]]]) -> None:
    rows = splits["train_strict_cc"]
    bad = [
        r.get("id")
        for r in rows
        if r.get("source_license") == "ODC-By-1.0"
        or r.get("license_tier") != "strict_ok"
        or "fineweb" in str(r.get("state_source", "")).lower()
    ]
    assert not bad, f"train_strict_cc içinde ODC-By-1.0 / FineWeb kaydı bulundu: {bad[:5]}"


def test_zero_document_id_leakage_across_splits(splits: dict[str, list[dict[str, Any]]]) -> None:
    checked = ["train_all_clean", "val", "test_in", "kor_test"]
    doc_sets = {name: {r["document_id"] for r in splits[name]} for name in checked}
    for i, a in enumerate(checked):
        for b in checked[i + 1 :]:
            overlap = doc_sets[a] & doc_sets[b]
            assert not overlap, f"{a} ile {b} arasında document_id sızıntısı: {list(overlap)[:5]}"


def test_all_records_have_valid_options_probs_and_gold_idx(splits: dict[str, list[dict[str, Any]]]) -> None:
    for name, rows in splits.items():
        assert len(rows) > 0, f"{name} boş olmamalı"
        for r in rows:
            opts = r["decider_options"]
            probs = r["decider_probs"]
            gold = r["gold_idx"]
            rid = r.get("id", "?")
            assert isinstance(opts, list) and 2 <= len(opts) <= 255, f"{name}/{rid}: geçersiz seçenek sayısı {len(opts)}"
            assert isinstance(probs, list) and len(probs) == len(opts), f"{name}/{rid}: probs uzunluğu uyumsuz"
            assert all(isinstance(p, (int, float)) and math.isfinite(p) and 0.0 <= p <= 1.0 for p in probs), (
                f"{name}/{rid}: olasılık aralığı geçersiz: {probs[:5]}"
            )
            assert abs(sum(probs) - 1.0) <= 1e-3, f"{name}/{rid}: olasılık toplamı 1.0 değil ({sum(probs)})"
            assert isinstance(gold, int) and 0 <= gold < len(opts), f"{name}/{rid}: geçersiz gold_idx={gold}"


def test_kor_test_balance(splits: dict[str, list[dict[str, Any]]]) -> None:
    kor = splits["kor_test"]
    assert len(kor) == 100

    noul_rows = [r for r in kor if r["question_type"] == "noul"]
    assert noul_rows, "kor_test içinde noul soruları olmalı"
    noul_true_ratio = sum(1 for r in noul_rows if r["decider_probs"][1] >= 0.5) / len(noul_rows)
    assert 0.40 <= noul_true_ratio <= 0.60, f"noul_true_ratio aralık dışı: {noul_true_ratio:.4f}"

    choice_rows = [r for r in kor if r["question_type"] == "choice"]
    assert choice_rows, "kor_test içinde choice soruları olmalı"
    gold_positions = {r["gold_idx"] for r in choice_rows}
    assert len(gold_positions) >= 4, f"choice sorularında en az 4 farklı gold_idx olmalı, bulunan: {sorted(gold_positions)}"


def test_simetri_test_is_exact_reverse_of_kor_test_choice(splits: dict[str, list[dict[str, Any]]]) -> None:
    kor_choice = {r["id"]: r for r in splits["kor_test"] if r["question_type"] == "choice"}
    sym = splits["simetri_test"]
    assert len(sym) == 36
    assert len(sym) == len(kor_choice)

    for s in sym:
        assert s["id"].endswith("_rev"), f"simetri kaydı _rev ile bitmiyor: {s['id']}"
        orig_id = s["id"][:-4]
        assert orig_id in kor_choice, f"Asıl choice kaydı kor_test içinde yok: {orig_id}"
        orig = kor_choice[orig_id]
        assert s["decider_options"] == list(reversed(orig["decider_options"])), f"{s['id']} seçenek sırası tam ters değil"
        assert s["decider_probs"] == list(reversed(orig["decider_probs"])), f"{s['id']} olasılık sırası tam ters değil"
        expected_gold = len(orig["decider_options"]) - 1 - orig["gold_idx"]
        assert s["gold_idx"] == expected_gold, f"{s['id']} gold_idx={s['gold_idx']}, beklenen={expected_gold}"


def test_render_state_annotates_long_json_arrays() -> None:
    long_list = [{"name": f"item{i}"} for i in range(fd.ANNOTATE_MIN)]
    raw_json = json.dumps({"long": long_list, "short": ["a", "b"], "scalars": list(range(fd.ANNOTATE_MIN))}, ensure_ascii=False)
    rendered = fd.render_state(raw_json, state_format="json", index_arrays=True)
    parsed = json.loads(rendered)

    assert [x["_index"] for x in parsed["long"]] == list(range(fd.ANNOTATE_MIN))
    assert parsed["long"][3]["name"] == "item3"
    assert parsed["short"] == ["a", "b"]
    assert parsed["scalars"][0] == {"_index": 0, "value": 0}
    assert parsed["scalars"][-1] == {"_index": fd.ANNOTATE_MIN - 1, "value": fd.ANNOTATE_MIN - 1}

    # index_arrays=False iken _index eklenmemeli
    plain = json.loads(fd.render_state(raw_json, state_format="json", index_arrays=False))
    assert "_index" not in plain["long"][0]


def test_permute_question_preserves_option_prob_mapping_and_sum() -> None:
    q = fd.PackedQuestion(
        text="En uygun araç hangisi?",
        options=["arama", "hesaplayici", "takvim", "veritabani", "dosya"],
        probs=[0.05, 0.70, 0.10, 0.10, 0.05],
        qtype="choice",
        rec_id="perm_test",
        shuffle_options=True,
    )
    orig_map = dict(zip(q.options, q.probs))
    rng = random.Random(42)

    saw_change = False
    for _ in range(20):
        new_opts, new_probs, order = fd.permute_question(q, rng=rng)
        assert len(new_opts) == len(q.options)
        assert len(new_probs) == len(q.probs)
        assert sorted(order) == list(range(len(q.options)))
        assert abs(sum(new_probs) - 1.0) < 1e-12
        for opt, prob in zip(new_opts, new_probs):
            assert math.isclose(prob, orig_map[opt], rel_tol=1e-12, abs_tol=1e-12)
        if new_opts != q.options:
            saw_change = True

    assert saw_change, "Karıştırma en az bir denemede sırayı değiştirmeli"

    # rng=None sırayı korumalı
    same_opts, same_probs, same_order = fd.permute_question(q, rng=None)
    assert same_opts == q.options
    assert same_order == list(range(len(q.options)))
    assert abs(sum(same_probs) - 1.0) < 1e-12


def test_record_to_questions_isolated_score_preserves_count_and_weight() -> None:
    rec = {
        "id": "sc_test_1",
        "question_type": "score",
        "instructions": "Risk düzeyini puanlayın.",
        "score_legend": ["Çok düşük", "Düşük", "Orta", "Yüksek", "Kritik"],
        "decider_options": ["0: Çok düşük", "1: Düşük", "2: Orta", "3: Yüksek", "4: Kritik"],
        "decider_probs": [0.02, 0.08, 0.15, 0.60, 0.15],
        "disagreement": 0.2,
    }
    pqs = fd.record_to_questions(rec, score_mode="isolated", disagreement_floor=0.6)
    expected_total_weight = max(0.6, 1.0 - 0.2)
    assert len(pqs) == 5
    assert math.isclose(sum(pq.weight for pq in pqs), expected_total_weight, rel_tol=1e-12, abs_tol=1e-12)
    for j, pq in enumerate(pqs):
        assert pq.qtype == "score_iso"
        assert pq.options == ["no", "yes"]
        assert abs(sum(pq.probs) - 1.0) < 1e-12
        assert math.isclose(pq.probs[1], rec["decider_probs"][j], abs_tol=1e-6)
        assert pq.rec_id == f"sc_test_1#lvl{j}"
        assert "Proposed answer:" in pq.text
        assert rec["score_legend"][j] in pq.text


def test_encode_pack_with_fake_tokenizer_narrow_and_wide() -> None:
    tok = FakeTokenizer()
    fd._LABEL_CACHE.pop(id(tok), None)

    q_narrow = fd.PackedQuestion(
        text="Kategori hangisi?",
        options=["spor", "ekonomi", "kultur"],
        probs=[0.1, 0.8, 0.1],
        qtype="choice",
        weight=0.9,
        rec_id="q_narrow",
    )
    q_wide_opts = [f"secenek_{i}" for i in range(15)]
    q_wide_probs = [0.02] * 14 + [0.72]
    q_wide = fd.PackedQuestion(
        text="Geniş liste seçimi?",
        options=q_wide_opts,
        probs=q_wide_probs,
        qtype="choice",
        weight=1.0,
        rec_id="q_wide",
    )

    packed = fd.encode_pack(
        state_str="Kısa test bağlamı.",
        questions=[q_narrow, q_wide],
        tok=tok,
        rng=random.Random(7),
        max_ctx_tokens=128,
    )

    assert len(packed["slots"]) == 2
    assert packed["nopts"] == [3, 15]
    assert [len(p) for p in packed["probs"]] == [3, 15]
    assert packed["weights"] == [0.9, 1.0]
    assert packed["qtypes"] == ["choice", "choice"]
    assert packed["rec_ids"] == ["q_narrow", "q_wide"]

    for slot, probs, gold, nopt, perm in zip(
        packed["slots"], packed["probs"], packed["golds"], packed["nopts"], packed["perms"]
    ):
        assert 0 <= slot < len(packed["ids"])
        assert tok.decode([packed["ids"][slot]]) == "(", f"Slot '(' tokenına işaret etmeli, bulunan: {tok.decode([packed['ids'][slot]])!r}"
        assert abs(sum(probs) - 1.0) < 1e-12
        assert len(perm) == nopt
        assert gold == max(range(nopt), key=probs.__getitem__)

    # Geniş soru sonrasında AA.. etiketleri kullanılmadan en az A..O tek token harf üretilmeli
    labels, lab_ids, _ = fd.label_table(tok)
    assert len(labels) == 255
    assert len(lab_ids) == 255
    assert labels[:3] == ["A", "B", "C"]
    assert labels[26] == "AA"


def test_soft_decision_loss_nan_safe_and_prefers_aligned_logits() -> None:
    torch = pytest.importorskip("torch", reason="torch kurulu değil")

    nopts = torch.tensor([2, 4], dtype=torch.long)
    targets = torch.tensor(
        [
            [0.2, 0.8, 0.0, 0.0],
            [0.0, 0.1, 0.7, 0.2],
        ],
        dtype=torch.float32,
    )
    aligned = torch.tensor(
        [
            [-1.0, 2.0, float("inf"), float("-inf")],
            [-2.0, 0.0, 3.0, 0.5],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    misaligned = torch.tensor(
        [
            [3.0, -2.0, float("inf"), float("-inf")],
            [2.5, 1.0, -3.0, 0.0],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )

    loss_good, ce_good, brier_good = fd.soft_decision_loss(aligned, targets, nopts, weights=torch.tensor([1.0, 1.0]))
    loss_bad, ce_bad, brier_bad = fd.soft_decision_loss(misaligned, targets, nopts, weights=torch.tensor([1.0, 1.0]))

    for t in (loss_good, ce_good, brier_good, loss_bad, ce_bad, brier_bad):
        assert torch.isfinite(t).item(), f"Kayıp değeri sonlu olmalı: {t}"

    assert loss_good.item() < loss_bad.item()
    assert ce_good.item() < ce_bad.item()
    assert brier_good.item() < brier_bad.item()

    loss_good.backward()
    assert aligned.grad is not None
    assert torch.isfinite(aligned.grad[:, :2]).all()
    assert torch.isfinite(aligned.grad[1, :4]).all()


def test_karar_load_config_prefers_lora_over_base(tmp_path: Path) -> None:
    from src.megazeka_decision.karar import load_config

    base_dir = tmp_path / "base"
    lora_dir = tmp_path / "lora"
    base_dir.mkdir()
    lora_dir.mkdir()
    (base_dir / "decider_config.json").write_text(json.dumps({"temperature": 2.0}), encoding="utf-8")
    (lora_dir / "decider_config.json").write_text(
        json.dumps({"temperature": 1.2, "temperature_by_type": {"choice": 1.25}}),
        encoding="utf-8",
    )

    cfg = load_config(base_dir, lora_path=lora_dir)
    assert math.isclose(cfg["temperature"], 1.2)
    assert math.isclose(cfg["temperature_by_type"]["choice"], 1.25)

    fallback = load_config(tmp_path / "missing")
    assert math.isclose(fallback["temperature"], 1.0)
    assert fallback["isolated_levels"] is True
