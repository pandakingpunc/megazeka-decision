"""Megazeka-Decision Pro v1 (`t-tech/T-Decision-1-4B`) yerel çıkarım ve CLI aracı (MIT).

İki modu destekler:
1) `llama-server` native `POST /v1/systemone` istemcisi (`--server http://127.0.0.1:8080`) — önerilen, en hızlı (~55 ms/soru).
2) PyTorch `AutoModelForImageTextToText` + opsiyonel PEFT LoRA (`--model t-tech/T-Decision-1-4B --lora pandakingpunc/megazeka-decision-pro`).
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def load_pro_config(model_path: str | Path, lora_path: str | Path | None = None) -> dict[str, Any]:
    """Önce lora_path, sonra model_path içinden (yerel klasör veya HF Hub) pro_config.json yükler."""
    for candidate in (lora_path, model_path):
        if not candidate:
            continue
        p = Path(candidate) / "pro_config.json"
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
        if not Path(candidate).exists() and "/" in str(candidate):
            try:
                from huggingface_hub import hf_hub_download

                downloaded = hf_hub_download(repo_id=str(candidate), filename="pro_config.json")
                return json.loads(Path(downloaded).read_text(encoding="utf-8"))
            except Exception:
                pass
    return {"temperature": 1.0, "temperature_by_type": {"choice": 1.0, "noul": 1.0, "score": 1.0}}


def decide_via_systemone(server_url: str, state: Any, questions: dict[str, dict[str, Any]], timeout: float = 60.0) -> dict[str, Any]:
    """`llama-server` native `POST /v1/systemone` uç noktasına istek atar."""
    url = server_url.rstrip("/") + "/v1/systemone"
    data = json.dumps({"state": state, "questions": questions}, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


class MegazekaKararPro:
    """`t-tech/T-Decision-1-4B` ve Megazeka-Decision Pro v1 için tek geçişli PyTorch çıkarım sarmalayıcısı."""

    def __init__(
        self,
        model_path: str = "t-tech/T-Decision-1-4B",
        lora_path: str | None = "pandakingpunc/megazeka-decision-pro",
        device: str | None = None,
        temp_mode: str = "raw",
    ) -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoTokenizer
        from training.egit_pro import enable_bidirectional_full_attention
        from training.format_tdecision import load_new256_token_ids

        if temp_mode not in ("raw", "by_type", "global"):
            raise ValueError(f"Desteklenmeyen temp_mode: {temp_mode} (raw | by_type | global)")

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.temp_mode = temp_mode
        self.cfg = load_pro_config(model_path, lora_path=lora_path)
        self.tok = AutoTokenizer.from_pretrained(lora_path or model_path, trust_remote_code=False)
        model = AutoModelForImageTextToText.from_pretrained(model_path, dtype=self.dtype)
        enable_bidirectional_full_attention(model)
        if lora_path:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, lora_path)
            enable_bidirectional_full_attention(model)
        self.model = model.to(self.device).eval()
        self.label_ids = torch.tensor(load_new256_token_ids(model_path, self.tok), dtype=torch.long, device=self.device)

    def _temp_for(self, qtype: str) -> float:
        if self.temp_mode == "raw":
            return 1.0
        if self.temp_mode == "global":
            return float(self.cfg.get("temperature", 1.0))
        by_type = self.cfg.get("temperature_by_type") or {}
        return float(by_type.get(qtype, self.cfg.get("temperature", 1.0)))

    def decide(self, state: Any, questions: dict[str, dict[str, Any]], max_seq_tokens: int = 2560) -> dict[str, Any]:
        import torch
        from training.egit_pro import forward_last_full_logits
        from training.format_tdecision import compact_json, truncate_state_to_budget

        answers: dict[str, Any] = {}
        for qid, spec in questions.items():
            qtype = spec.get("type", "choice")
            ins = spec.get("instructions", spec.get("question", ""))
            crit = spec.get("criteria", spec.get("options"))

            if qtype == "choice":
                if isinstance(crit, dict):
                    names = list(crit.keys())
                    opts = [
                        str(k) if crit[k] in (None, "") else (crit[k] if isinstance(crit[k], str) else compact_json(crit[k]))
                        for k in names
                    ]
                else:
                    names = [str(x) for x in crit]
                    opts = list(names)
            elif qtype in ("noul", "bool"):
                qtype = "noul"
                c = crit if isinstance(crit, dict) else {}
                f_val, t_val = c.get("false"), c.get("true")
                opts = [
                    "False" if f_val in (None, "") else (f_val if isinstance(f_val, str) else compact_json(f_val)),
                    "True" if t_val in (None, "") else (t_val if isinstance(t_val, str) else compact_json(t_val)),
                ]
                names = [False, True]
            elif qtype == "score":
                levels = list(crit) if isinstance(crit, list) else [crit[k] for k in sorted(crit.keys(), key=float)]
                opts = [str(x) if isinstance(x, str) else compact_json(x) for x in levels]
                names = list(range(len(opts)))
            else:
                raise ValueError(f"Desteklenmeyen soru tipi: {qtype}")

            ids = truncate_state_to_budget(state, ins, opts, self.tok, max_seq_tokens=max_seq_tokens)
            input_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
            attn = torch.ones_like(input_ids)
            slots = torch.tensor([len(ids) - 1], dtype=torch.long, device=self.device)

            with torch.no_grad():
                full_logits = forward_last_full_logits(self.model, input_ids, attn, slots)[0].float()
                allowed = full_logits.index_select(-1, self.label_ids[: len(opts)])
                T = self._temp_for(qtype)
                probs = torch.softmax(allowed / T, dim=-1).tolist()

            if qtype == "noul":
                answers[qid] = {
                    "type": "noul",
                    "value": bool(probs[1] >= 0.5),
                    "probability_true": round(float(probs[1]), 4),
                    "probability_false": round(float(probs[0]), 4),
                }
            elif qtype == "score":
                best_i = max(range(len(probs)), key=probs.__getitem__)
                expected = sum(i * p for i, p in enumerate(probs))
                answers[qid] = {
                    "type": "score",
                    "value": best_i,
                    "expected_score": round(float(expected), 4),
                    "probs": {str(i): round(float(p), 4) for i, p in enumerate(probs)},
                }
            else:
                best_i = max(range(len(probs)), key=probs.__getitem__)
                answers[qid] = {
                    "type": "choice",
                    "value": names[best_i],
                    "confidence": round(float(probs[best_i]), 4),
                    "probs": {str(n): round(float(p), 4) for n, p in zip(names, probs)},
                }
        return {"answers": answers}


def main() -> None:
    ap = argparse.ArgumentParser(description="Megazeka-Decision Pro v1 yerel karar CLI")
    ap.add_argument("--server", default=None, help="Çalışan llama-server URL'i (ör. http://127.0.0.1:8080 -> /v1/systemone)")
    ap.add_argument("--model", default="t-tech/T-Decision-1-4B", help="PyTorch taban model yolu veya HF repo ID")
    ap.add_argument("--lora", default="pandakingpunc/megazeka-decision-pro", help="PEFT LoRA yolu veya HF repo ID ('none' ile kapatılır)")
    ap.add_argument("--temp-mode", default="raw", choices=["raw", "by_type", "global"], help="Sıcaklık modu (önerilen: raw)")
    ap.add_argument("--state", required=True, help="Karar verilecek metin veya JSON")
    ap.add_argument("--questions-json", required=True, help="System One questions JSON dizesi")
    args = ap.parse_args()

    try:
        state_val: Any = json.loads(args.state)
    except Exception:
        state_val = args.state
    questions = json.loads(args.questions_json)

    if args.server:
        out = decide_via_systemone(args.server, state_val, questions)
    else:
        lora = None if (not args.lora or args.lora.lower() == "none") else args.lora
        runner = MegazekaKararPro(args.model, lora_path=lora, temp_mode=args.temp_mode)
        out = runner.decide(state_val, questions)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
