"""Megazeka-Decision yerel çıkarım ve CLI aracı (MIT).

PyTorch (HF/birleştirilmiş/LoRA) veya `decider-ai` / GGUF üzerinden System One formatında
(`choice`, `noul`, `score`) tek geçişli kalibre karar olasılıkları üretir.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# Proje kökünden `training.format_decider` erişimi
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def load_config(model_path: str | Path, lora_path: str | Path | None = None) -> dict[str, Any]:
    """Önce lora_path, sonra model_path içinden (yerel klasör veya HF Hub) decider_config.json yükler."""
    for candidate in (lora_path, model_path):
        if not candidate:
            continue
        p = Path(candidate) / "decider_config.json"
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
        if not Path(candidate).exists() and "/" in str(candidate):
            try:
                from huggingface_hub import hf_hub_download
                downloaded = hf_hub_download(repo_id=str(candidate), filename="decider_config.json")
                return json.loads(Path(downloaded).read_text(encoding="utf-8"))
            except Exception:
                pass
    return {"temperature": 1.0, "temperature_by_type": {"choice": 1.0, "noul": 1.0, "score": 1.0}, "isolated_levels": True}


class MegazekaKarar:
    """`Mapika/decider-2b` ve Megazeka-Decision Flash ağırlıkları için yalın PyTorch çıkarım sarmalayıcısı."""

    def __init__(
        self,
        model_path: str,
        lora_path: str | None = None,
        device: str | None = None,
        temp_mode: str = "raw",
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from training.format_decider import letter_ids

        if temp_mode not in ("raw", "by_type", "global"):
            raise ValueError(f"Desteklenmeyen temp_mode: {temp_mode} (raw | by_type | global)")

        if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
            torch.backends.cuda.enable_cudnn_sdp(False)

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.bfloat16 if self.device.startswith("cuda") else torch.float32
        self.temp_mode = temp_mode
        self.cfg = load_config(model_path, lora_path=lora_path)
        self.tok = AutoTokenizer.from_pretrained(lora_path or model_path)
        lm = AutoModelForCausalLM.from_pretrained(model_path, dtype=self.dtype)
        if lora_path:
            from peft import PeftModel
            lm = PeftModel.from_pretrained(lm, lora_path)
        self.lm = lm.to(self.device).eval()
        self.letters = torch.tensor(letter_ids(self.tok), device=self.device)

    def _temp_for(self, qtype: str) -> float:
        if self.temp_mode == "raw":
            return 1.0
        if self.temp_mode == "global":
            return float(self.cfg.get("temperature", 1.0))
        by_type = self.cfg.get("temperature_by_type") or {}
        if qtype in by_type:
            return float(by_type[qtype])
        return float(self.cfg.get("temperature", 1.0))

    def decide(self, state: str | dict[str, Any], questions: dict[str, dict[str, Any]], max_ctx_tokens: int = 2560) -> dict[str, Any]:
        import torch
        import torch.nn.functional as F
        from training.format_decider import PackedQuestion, encode_pack, render_state, strip_level_number, ISOLATED_TEMPLATE

        state_str = render_state(state, "json" if isinstance(state, (dict, list)) else "text")
        isolated = bool(self.cfg.get("isolated_levels", True))

        pqs: list[PackedQuestion] = []
        plan: list[tuple[str, str, int, int, list[Any]]] = []

        for qid, spec in questions.items():
            qtype = spec.get("type", "choice")
            ins = str(spec.get("instructions", spec.get("question", "")))
            crit = spec.get("criteria", spec.get("options"))
            start = len(pqs)
            if qtype == "choice":
                if isinstance(crit, dict):
                    names = list(crit.keys())
                    opts = [f"{k}: {crit[k]}" if crit[k] not in (None, "") else str(k) for k in names]
                else:
                    names = [str(x) for x in crit]
                    opts = list(names)
                pqs.append(PackedQuestion(ins, opts, [1.0 / len(opts)] * len(opts), "choice", shuffle_options=False))
                plan.append((qid, "choice", start, 1, names))
            elif qtype in ("noul", "bool"):
                c = crit if isinstance(crit, dict) else {}
                opts = [
                    f"no: {c['false']}" if c.get("false") else "no",
                    f"yes: {c['true']}" if c.get("true") else "yes",
                ]
                pqs.append(PackedQuestion(ins, opts, [0.5, 0.5], "noul", shuffle_options=False))
                plan.append((qid, "noul", start, 1, [False, True]))
            elif qtype == "score":
                levels = list(crit) if isinstance(crit, list) else [crit[k] for k in sorted(crit.keys(), key=float)]
                if isolated:
                    for lvl in levels:
                        qt = ISOLATED_TEMPLATE.format(q=ins, level=strip_level_number(str(lvl)))
                        pqs.append(PackedQuestion(qt, ["no", "yes"], [0.5, 0.5], "score_iso", shuffle_options=False))
                    plan.append((qid, "score_iso", start, len(levels), list(range(len(levels)))))
                else:
                    opts = [f"{i}: {lvl}" for i, lvl in enumerate(levels)]
                    pqs.append(PackedQuestion(ins, opts, [1.0 / len(opts)] * len(opts), "score", shuffle_options=False))
                    plan.append((qid, "score", start, 1, list(range(len(levels)))))
            else:
                raise ValueError(f"Desteklenmeyen soru tipi: {qtype}")

        item = encode_pack(state_str, pqs, self.tok, rng=None, max_ctx_tokens=max_ctx_tokens)
        input_ids = torch.tensor([item["ids"]], dtype=torch.long, device=self.device)
        attn = torch.ones_like(input_ids)
        slots = torch.tensor(item["slots"], dtype=torch.long, device=self.device)
        sbatch = torch.zeros_like(slots)

        with torch.no_grad():
            base_lm = self.lm.get_base_model() if hasattr(self.lm, "get_base_model") else self.lm
            backbone = getattr(base_lm, "model", None)
            lm_head = getattr(base_lm, "lm_head", None)
            if backbone is not None and lm_head is not None:
                h = backbone(input_ids=input_ids, attention_mask=attn).last_hidden_state
                hs = h[sbatch, slots]
                W = lm_head.weight[self.letters]
                logits = F.linear(hs, W).float()
            else:
                out_logits = self.lm(input_ids=input_ids, attention_mask=attn).logits
                logits = out_logits[sbatch, slots][:, self.letters].float()

        answers: dict[str, Any] = {}
        for qid, kind, start, count, names in plan:
            if kind == "score_iso":
                T = self._temp_for("score")
                fit: list[float] = []
                for j in range(count):
                    row_l = logits[start + j, :2] / T
                    fit.append(float(torch.softmax(row_l, dim=-1)[1].item()))
                tot = sum(fit) or 1e-9
                probs = [x / tot for x in fit]
                best_i = max(range(len(probs)), key=probs.__getitem__)
                answers[qid] = {
                    "type": "score",
                    "value": names[best_i],
                    "probs": {str(n): round(p, 4) for n, p in zip(names, probs)},
                    "fit_mass": round(tot, 4),
                }
            else:
                T = self._temp_for(kind)
                k = len(names)
                probs = torch.softmax(logits[start, :k] / T, dim=-1).tolist()
                if kind == "noul":
                    answers[qid] = {
                        "type": "noul",
                        "value": bool(probs[1] >= 0.5),
                        "probability_true": round(float(probs[1]), 4),
                        "probability_false": round(float(probs[0]), 4),
                    }
                else:
                    best_i = max(range(k), key=probs.__getitem__)
                    answers[qid] = {
                        "type": kind,
                        "value": names[best_i],
                        "confidence": round(float(probs[best_i]), 4),
                        "probs": {str(n): round(float(p), 4) for n, p in zip(names, probs)},
                    }
        return {"answers": answers}


def main() -> None:
    ap = argparse.ArgumentParser(description="Megazeka-Decision yerel karar CLI")
    ap.add_argument("--model", required=True, help="Model klasörü veya HF repo ID (ör. Mapika/decider-2b)")
    ap.add_argument("--lora", default=None, help="Opsiyonel LoRA adaptör yolu veya HF repo ID (ör. pandakingpunc/megazeka-decision-flash)")
    ap.add_argument("--temp-mode", default="raw", choices=["raw", "by_type", "global"], help="Sıcaklık modu: raw (T=1.0, keskin ECE) | by_type | global")
    ap.add_argument("--state", required=True, help="Karar verilecek metin veya JSON")
    ap.add_argument("--questions-json", required=True, help="System One questions JSON dizesi")
    args = ap.parse_args()

    runner = MegazekaKarar(args.model, lora_path=args.lora, temp_mode=args.temp_mode)
    questions = json.loads(args.questions_json)
    out = runner.decide(args.state, questions)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
