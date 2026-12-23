#!/usr/bin/env python3
"""Megazeka-Decision Flash — GGUF dönüştürme (F16 / Q8_0 / Q4_K_M) ve PyTorch parity doğrulama betiği."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from format_decider import (  # noqa: E402
    ISOLATED_TEMPLATE,
    LETTERS,
    letter_ids,
    strip_level_number,
)

# 5 Türkçe duman örneği (choice, noul, score) — parity testi için
TURKISH_SMOKE_EXAMPLES: list[dict[str, Any]] = [
    {
        "id": "smoke_choice_routing",
        "question_type": "choice",
        "state": "Merhaba, 914502 numaralı siparişimde kredi kartımdan 2.150 TL iki kez çekildi. Fazla tutarın iadesini istiyorum.",
        "instructions": "Bu müşteri talebi hangi departmana yönlendirilmelidir?",
        "options": [
            "kargo_lojistik: Teslimat gecikmesi ve kurye sorunları",
            "teknik_destek: Uygulama hatası ve sistem arızası",
            "odeme_fatura: Çift çekim, iade ve ödeme sorunları",
            "urun_bilgi: Stok ve ürün özelliği soruları",
        ],
    },
    {
        "id": "smoke_choice_ironi",
        "question_type": "choice",
        "state": "Harika bir kargo deneyimi gerçekten! Kırılır yazılı porselen takımı un ufak edip getirmeyi başarmışsınız, tebrikler.",
        "instructions": "Bu yorumun gerçek duygusu hangisidir?",
        "options": [
            "olumlu: Gerçek memnuniyet ve övgü",
            "olumsuz: Şikayet, hayal kırıklığı veya alaycı eleştiri",
            "notr: Tarafsız bilgi aktarımı",
        ],
    },
    {
        "id": "smoke_noul_iptal",
        "question_type": "noul",
        "state": "Siparişimin teslimat adresini Kadıköy yerine Üsküdar olarak güncellemek istiyorum, ürünleri iptal etmeyin lütfen.",
        "instructions": "Müşteri mevcut siparişini iptal etmek istiyor mu?",
        "options": [
            "no: Siparişi iptal etmiyor, yalnızca adres değişikliği istiyor",
            "yes: Siparişin iptalini talep ediyor",
        ],
    },
    {
        "id": "smoke_noul_guvenlik",
        "question_type": "noul",
        "state": "Tanımadığım bir cihazdan Ankara'dan hesabıma giriş yapılmış ve şifre sıfırlama maili gelmiş, hemen hesabımı dondurun!",
        "instructions": "Bu talep acil hesap güvenliği müdahalesi gerektiriyor mu?",
        "options": [
            "no: Rutin bilgi talebi, güvenlik riski yok",
            "yes: Yetkisiz erişim şüphesi var, acil güvenlik kilidi gerekiyor",
        ],
    },
    {
        "id": "smoke_score_ofke",
        "question_type": "score",
        "state": "5 gundur subede bekliyo kargo bi turlu dagitima cikmadi ne acan var ne bakan bu ne sorumsuzluk!",
        "instructions": "Müşterinin mesajdaki öfke/memnuniyetsizlik düzeyini puanlayın.",
        "score_legend": [
            "Sakin ve memnun",
            "Hafif tedirgin veya nötr",
            "Belirgin şekilde şikayetçi",
            "Çok öfkeli ve sert tepkili",
        ],
    },
]


def run_cmd(cmd: list[str], cwd: Path | None = None) -> None:
    print(f"[cmd] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def find_quantize_binary(llama_cpp_dir: Path) -> Path | None:
    candidates = [
        llama_cpp_dir / "build" / "bin" / "llama-quantize",
        llama_cpp_dir / "build" / "bin" / "Release" / "llama-quantize.exe",
        llama_cpp_dir / "build" / "bin" / "llama-quantize.exe",
        llama_cpp_dir / "llama-quantize",
    ]
    for c in candidates:
        if c.exists():
            return c
    which = shutil.which("llama-quantize")
    return Path(which) if which else None


def ensure_llama_cpp(llama_cpp_dir: Path, repo_url: str, build_quantize: bool = True) -> tuple[Path, Path | None]:
    """llama.cpp reposunu hazırlar ve gerekirse llama-quantize ikilisini derler."""
    convert_script = llama_cpp_dir / "convert_hf_to_gguf.py"
    if not convert_script.exists():
        llama_cpp_dir.parent.mkdir(parents=True, exist_ok=True)
        print(f"[llama.cpp] Klonlanıyor: {repo_url} -> {llama_cpp_dir}", flush=True)
        run_cmd(["git", "clone", "--depth", "1", repo_url, str(llama_cpp_dir)])

    if not convert_script.exists():
        raise FileNotFoundError(f"convert_hf_to_gguf.py bulunamadı: {convert_script}")

    # GGUF Python paketini kontrol et
    try:
        import gguf  # noqa: F401
    except ImportError:
        gguf_py = llama_cpp_dir / "gguf-py"
        if gguf_py.exists():
            print("[llama.cpp] gguf-py kuruluyor...", flush=True)
            run_cmd([sys.executable, "-m", "pip", "install", "-q", str(gguf_py)])
        else:
            print("[llama.cpp] gguf paketi kuruluyor...", flush=True)
            run_cmd([sys.executable, "-m", "pip", "install", "-q", "gguf", "sentencepiece", "protobuf"])

    quant_bin = find_quantize_binary(llama_cpp_dir)
    if build_quantize and quant_bin is None:
        print("[llama.cpp] llama-quantize CPU ile derleniyor...", flush=True)
        build_dir = llama_cpp_dir / "build"
        run_cmd(
            [
                "cmake",
                "-S",
                str(llama_cpp_dir),
                "-B",
                str(build_dir),
                "-DGGML_CUDA=OFF",
                "-DLLAMA_BUILD_TESTS=OFF",
                "-DLLAMA_BUILD_EXAMPLES=OFF",
                "-DLLAMA_BUILD_SERVER=OFF",
            ]
        )
        jobs = str(max(2, os.cpu_count() or 4))
        run_cmd(
            [
                "cmake",
                "--build",
                str(build_dir),
                "--config",
                "Release",
                "--target",
                "llama-quantize",
                "-j",
                jobs,
            ]
        )
        quant_bin = find_quantize_binary(llama_cpp_dir)
        if quant_bin is None:
            raise RuntimeError("llama-quantize derlendi ancak ikili dosya bulunamadı.")

    return convert_script, quant_bin


def build_single_prompt(state: str, q_text: str, options: list[str]) -> str:
    lines = [f"Context:\n{state}\n\nQuestion: {q_text}\nOptions:"]
    for j, opt in enumerate(options):
        lines.append(f"\n({LETTERS[j]}) {opt}")
    lines.append("\nAnswer: (")
    return "".join(lines)


def softmax_np(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    t = max(float(temp), 1e-6)
    z = logits.astype(np.float64) / t
    z = z - np.max(z)
    ex = np.exp(z)
    return ex / np.sum(ex)


def combine_isolated(level_logits_no_yes: np.ndarray, temp: float = 1.0) -> np.ndarray:
    t = max(float(temp), 1e-6)
    diff = (level_logits_no_yes[:, 1].astype(np.float64) - level_logits_no_yes[:, 0].astype(np.float64)) / t
    p_yes = 1.0 / (1.0 + np.exp(-np.clip(diff, -60.0, 60.0)))
    s = float(np.sum(p_yes))
    return (p_yes / s) if s > 0 else np.full((len(p_yes),), 1.0 / len(p_yes), dtype=np.float64)


def example_prompts(ex: dict[str, Any]) -> tuple[list[str], int, bool]:
    if ex["question_type"] == "score":
        prompts = [
            build_single_prompt(
                ex["state"],
                ISOLATED_TEMPLATE.format(q=ex["instructions"], level=strip_level_number(lvl)),
                ["no", "yes"],
            )
            for lvl in ex["score_legend"]
        ]
        return prompts, 2, True
    return [build_single_prompt(ex["state"], ex["instructions"], ex["options"])], len(ex["options"]), False


def load_temperatures(model_dir: Path, config_path: Path | None) -> tuple[float, dict[str, float]]:
    candidates = [config_path] if config_path else [model_dir / "decider_config.json", model_dir.parent / "decider_config.json"]
    for c in candidates:
        if c is not None and c.exists():
            with c.open("r", encoding="utf-8") as f:
                cfg = json.load(f)
            t_global = float(cfg.get("temperature", 1.0))
            t_map = {k: float(v) for k, v in cfg.get("temperature_by_type", {}).items()}
            return t_global, t_map
    return 1.0, {}


def infer_pytorch_smoke(
    model_dir: Path,
    examples: list[dict[str, Any]],
    t_global: float,
    t_by_type: dict[str, float],
) -> dict[str, np.ndarray]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if torch.cuda.is_available():
        torch.backends.cuda.enable_cudnn_sdp(False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tok = AutoTokenizer.from_pretrained(str(model_dir))
    l_ids_all = letter_ids(tok)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        low_cpu_mem_usage=True,
    )
    model.to(device)
    model.eval()

    out: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for ex in examples:
            prompts, k, is_iso = example_prompts(ex)
            temp = t_by_type.get(ex["question_type"], t_global)
            l_ids_t = torch.tensor(l_ids_all[:k], dtype=torch.long, device=device)
            raw_list: list[np.ndarray] = []
            for prompt in prompts:
                ids = tok.encode(prompt, add_special_tokens=False)
                inp = torch.tensor([ids], dtype=torch.long, device=device)
                logits = model(input_ids=inp, use_cache=False).logits[0, -1, l_ids_t]
                raw_list.append(logits.float().cpu().numpy())
            if is_iso:
                out[ex["id"]] = combine_isolated(np.stack(raw_list, axis=0), temp=temp)
            else:
                out[ex["id"]] = softmax_np(raw_list[0], temp=temp)

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def infer_gguf_smoke_llama_cpp(
    gguf_path: Path,
    examples: list[dict[str, Any]],
    t_global: float,
    t_by_type: dict[str, float],
) -> dict[str, np.ndarray]:
    from llama_cpp import Llama

    llm = Llama(
        model_path=str(gguf_path),
        n_ctx=2048,
        logits_all=True,
        verbose=False,
    )
    letter_tok_ids: list[int] = []
    for ch in LETTERS:
        toks = llm.tokenize(ch.encode("utf-8"), add_bos=False, special=False)
        if len(toks) != 1:
            raise RuntimeError(f"GGUF tokenizer '{ch}' için tek token üretmedi: {toks}")
        letter_tok_ids.append(int(toks[0]))

    out: dict[str, np.ndarray] = {}
    for ex in examples:
        prompts, k, is_iso = example_prompts(ex)
        temp = t_by_type.get(ex["question_type"], t_global)
        sel_ids = letter_tok_ids[:k]
        raw_list: list[np.ndarray] = []
        for prompt in prompts:
            toks = llm.tokenize(prompt.encode("utf-8"), add_bos=False, special=False)
            llm.reset()
            llm.eval(toks)
            last_logits = np.asarray(llm.scores[len(toks) - 1], dtype=np.float64)
            raw_list.append(last_logits[sel_ids])
        if is_iso:
            out[ex["id"]] = combine_isolated(np.stack(raw_list, axis=0), temp=temp)
        else:
            out[ex["id"]] = softmax_np(raw_list[0], temp=temp)
    return out


def infer_gguf_smoke_decider_ai(
    gguf_path: Path,
    examples: list[dict[str, Any]],
    t_global: float,
    t_by_type: dict[str, float],
) -> dict[str, np.ndarray]:
    """decider-ai kuruluysa GGUF çıkarımı yapar; mevcut değilse ImportError fırlatır."""
    import decider  # type: ignore

    # decider-ai kütüphanesinin GGUF arka ucu varsa kullan
    if not hasattr(decider, "Decider"):
        raise ImportError("decider paketi Decider sınıfını içermiyor")

    client = decider.Decider(str(gguf_path))
    out: dict[str, np.ndarray] = {}
    for ex in examples:
        temp = t_by_type.get(ex["question_type"], t_global)
        qtype = ex["question_type"]
        if qtype == "score":
            res = client.decide(
                state=ex["state"],
                question=ex["instructions"],
                options=ex["score_legend"],
                question_type="score",
                temperature=temp,
            )
        else:
            res = client.decide(
                state=ex["state"],
                question=ex["instructions"],
                options=ex["options"],
                question_type=qtype,
                temperature=temp,
            )
        probs = np.asarray(res["probs"] if isinstance(res, dict) else res.probs, dtype=np.float64)
        out[ex["id"]] = probs / np.sum(probs)
    return out


def verify_parity(
    model_dir: Path,
    gguf_files: list[Path],
    config_path: Path | None,
    out_path: Path,
) -> dict[str, Any]:
    """5 Türkçe duman örneğinde PyTorch vs GGUF olasılık tutarlılığını doğrular."""
    t_global, t_by_type = load_temperatures(model_dir, config_path)
    print(
        f"[parity] 5 Türkçe duman örneği çalıştırılıyor (T_global={t_global}, T_by_type={t_by_type})...",
        flush=True,
    )

    backend = None
    try:
        import llama_cpp  # noqa: F401

        backend = "llama-cpp-python"
    except ImportError:
        try:
            import decider  # noqa: F401

            backend = "decider-ai"
        except ImportError:
            backend = None

    if backend is None:
        report = {
            "status": "skipped_missing_runtime",
            "message": (
                "Parity testi için `llama-cpp-python` veya `decider-ai` kurulu değil. "
                "Kurmak için: `pip install llama-cpp-python` veya `pip install decider-ai`."
            ),
            "gguf_files": [str(p) for p in gguf_files],
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"[parity uyarısı] {report['message']}", flush=True)
        return report

    print(f"[parity] GGUF çıkarım arka ucu: {backend}", flush=True)
    pt_probs = infer_pytorch_smoke(model_dir, TURKISH_SMOKE_EXAMPLES, t_global, t_by_type)

    results: dict[str, Any] = {}
    for gpath in gguf_files:
        print(f"[parity] Ölçülüyor: {gpath.name}", flush=True)
        if backend == "llama-cpp-python":
            gg_probs = infer_gguf_smoke_llama_cpp(gpath, TURKISH_SMOKE_EXAMPLES, t_global, t_by_type)
        else:
            gg_probs = infer_gguf_smoke_decider_ai(gpath, TURKISH_SMOKE_EXAMPLES, t_global, t_by_type)

        per_example: list[dict[str, Any]] = []
        matches = 0
        l1s: list[float] = []
        tvds: list[float] = []
        max_abs_diffs: list[float] = []

        for ex in TURKISH_SMOKE_EXAMPLES:
            eid = ex["id"]
            p_pt = pt_probs[eid]
            p_gg = gg_probs[eid]
            l1 = float(np.sum(np.abs(p_pt - p_gg)))
            tvd = 0.5 * l1
            mad = float(np.max(np.abs(p_pt - p_gg)))
            match = int(np.argmax(p_pt)) == int(np.argmax(p_gg))
            if match:
                matches += 1
            l1s.append(l1)
            tvds.append(tvd)
            max_abs_diffs.append(mad)
            per_example.append(
                {
                    "id": eid,
                    "question_type": ex["question_type"],
                    "pytorch_probs": [round(float(x), 5) for x in p_pt],
                    "gguf_probs": [round(float(x), 5) for x in p_gg],
                    "argmax_match": match,
                    "l1": round(l1, 6),
                    "tvd": round(tvd, 6),
                    "max_abs_diff": round(mad, 6),
                }
            )

        summary = {
            "gguf_path": str(gpath),
            "size_mb": round(gpath.stat().st_size / (1024 * 1024), 2),
            "argmax_match_rate": round(matches / len(TURKISH_SMOKE_EXAMPLES), 4),
            "mean_l1": round(float(np.mean(l1s)), 6),
            "max_l1": round(float(np.max(l1s)), 6),
            "mean_tvd": round(float(np.mean(tvds)), 6),
            "max_abs_prob_diff": round(float(np.max(max_abs_diffs)), 6),
            "examples": per_example,
        }
        results[gpath.name] = summary
        print(
            f"  -> {gpath.name}: match={summary['argmax_match_rate']:.2%} | "
            f"mean_l1={summary['mean_l1']:.4f} | max_diff={summary['max_abs_prob_diff']:.4f}",
            flush=True,
        )

    report = {
        "status": "ok",
        "backend": backend,
        "model_dir": str(model_dir),
        "temperature": t_global,
        "temperature_by_type": t_by_type,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "results": results,
    }
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"[parity] Rapor kaydedildi: {out_path}", flush=True)
    return report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Megazeka-Decision Flash — HF bf16 -> GGUF (F16/Q8_0/Q4_K_M) ve parity doğrulama"
    )
    p.add_argument("--model-dir", type=Path, required=True, help="Birleştirilmiş bf16 Hugging Face model klasörü")
    p.add_argument("--out-dir", type=Path, required=True, help="GGUF çıktı klasörü")
    p.add_argument("--prefix", type=str, default="megazeka-decision-flash", help="GGUF dosya adı ön eki")
    p.add_argument(
        "--quants",
        type=str,
        default="F16,Q8_0,Q4_K_M",
        help="Üretilecek biçimler (virgülle ayrılmış; F16 ara dosya olarak da kullanılır)",
    )
    p.add_argument(
        "--llama-cpp-dir",
        type=Path,
        default=Path("/content/llama.cpp") if os.name != "nt" else Path("llama.cpp"),
        help="llama.cpp klon/çalışma klasörü",
    )
    p.add_argument(
        "--llama-cpp-repo",
        type=str,
        default="https://github.com/ggml-org/llama.cpp.git",
        help="llama.cpp Git deposu URL'si",
    )
    p.add_argument("--config", type=Path, default=None, help="Opsiyonel decider_config.json yolu")
    p.add_argument("--verify-parity", action="store_true", help="5 Türkçe duman örneğinde PyTorch vs GGUF parity kontrolü yap")
    p.add_argument("--skip-convert", action="store_true", help="Dönüştürmeyi atla, yalnızca mevcut GGUF'larla parity kontrolü yap")
    p.add_argument("--strict-parity", action="store_true", help="Parity arka ucu yoksa hata kodu ile çık")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    requested = [q.strip().upper() for q in args.quants.split(",") if q.strip()]
    f16_path = args.out_dir / f"{args.prefix}-F16.gguf"
    quant_targets = [q for q in requested if q != "F16"]
    exported_files: list[Path] = []

    if not args.skip_convert:
        if not args.model_dir.exists():
            raise FileNotFoundError(f"Model klasörü bulunamadı: {args.model_dir}")

        convert_script, quant_bin = ensure_llama_cpp(
            args.llama_cpp_dir,
            args.llama_cpp_repo,
            build_quantize=bool(quant_targets),
        )

        # 1. HF bf16 -> GGUF F16
        print(f"[gguf] HF -> F16 dönüştürülüyor: {f16_path}", flush=True)
        run_cmd(
            [
                sys.executable,
                str(convert_script),
                str(args.model_dir),
                "--outfile",
                str(f16_path),
                "--outtype",
                "f16",
            ]
        )
        if "F16" in requested:
            exported_files.append(f16_path)

        # 2. F16 -> Q8_0, Q4_K_M ...
        if quant_targets:
            assert quant_bin is not None
            for q in quant_targets:
                q_path = args.out_dir / f"{args.prefix}-{q}.gguf"
                print(f"[gguf] Kuantize ediliyor ({q}): {q_path}", flush=True)
                run_cmd([str(quant_bin), str(f16_path), str(q_path), q])
                exported_files.append(q_path)

        # decider_config.json varsa çıktı klasörüne de kopyala
        cfg_src = args.config or (args.model_dir / "decider_config.json")
        if cfg_src.exists():
            shutil.copy2(cfg_src, args.out_dir / "decider_config.json")
    else:
        for q in requested:
            p = args.out_dir / f"{args.prefix}-{q}.gguf"
            if p.exists():
                exported_files.append(p)
        if not exported_files:
            raise FileNotFoundError(f"{args.out_dir} içinde doğrulama için GGUF dosyası bulunamadı.")

    print("\n[gguf] Üretilen dosyalar:", flush=True)
    for ef in exported_files:
        sz_mb = ef.stat().st_size / (1024 * 1024)
        print(f"  - {ef} ({sz_mb:.1f} MB)", flush=True)

    if args.verify_parity:
        parity_path = args.out_dir / "parity_report.json"
        rep = verify_parity(args.model_dir, exported_files, args.config, parity_path)
        if args.strict_parity and rep.get("status") != "ok":
            raise SystemExit(1)


if __name__ == "__main__":
    main()
