#!/usr/bin/env python3
"""Megazeka-Decision Pro v1 — GGUF dönüştürme (BF16 / Q8_0 / Q4_K_M + mmproj) ve
llama.cpp native `/v1/systemone` metadata sarmalama betiği.

- `convert_hf_to_gguf.py` ile `merged_bf16` -> BF16 GGUF (+ opsiyonel `mmproj-BF16.gguf`)
- `llama-quantize` ile `Q8_0` ve `Q4_K_M`
- Her GGUF'a `qwen35.decision.type = "pplx-decider"`, `qwen35.attention.causal = False` (yoksa)
  ve `systemone` şablonu (`training/tdecision_systemone.jinja`) tensör SHA-256 değişmediği
  doğrulanarak eklenir (doğrudan `llama-server` `POST /v1/systemone` hazır!).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent


def run_cmd(cmd: list[str], cwd: Path | None = None) -> None:
    print(f"[cmd] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def find_quantize_binary(llama_cpp_dir: Path) -> Path | None:
    for c in [
        llama_cpp_dir / "build" / "bin" / "llama-quantize",
        llama_cpp_dir / "build" / "bin" / "Release" / "llama-quantize.exe",
        llama_cpp_dir / "build" / "bin" / "llama-quantize.exe",
        llama_cpp_dir / "llama-quantize",
    ]:
        if c.exists():
            return c
    which = shutil.which("llama-quantize")
    return Path(which) if which else None


def ensure_llama_cpp(llama_cpp_dir: Path, repo_url: str, build_quantize: bool = True) -> tuple[Path, Path | None]:
    convert_script = llama_cpp_dir / "convert_hf_to_gguf.py"
    if not convert_script.exists():
        llama_cpp_dir.parent.mkdir(parents=True, exist_ok=True)
        run_cmd(["git", "clone", "--depth", "1", repo_url, str(llama_cpp_dir)])

    try:
        import gguf  # noqa: F401
    except ImportError:
        gguf_py = llama_cpp_dir / "gguf-py"
        if gguf_py.exists():
            run_cmd([sys.executable, "-m", "pip", "install", "-q", str(gguf_py)])
        else:
            run_cmd([sys.executable, "-m", "pip", "install", "-q", "gguf", "sentencepiece", "protobuf"])

    quant_bin = find_quantize_binary(llama_cpp_dir)
    if build_quantize and quant_bin is None:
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
            raise RuntimeError("llama-quantize derlendi ancak ikili bulunamadı.")

    return convert_script, quant_bin


def graft_systemone_metadata(gguf_path: Path, template_path: Path) -> str:
    """GGUF dosyasına native llama.cpp `/v1/systemone` metadata'sını tensörleri değiştirmeden ekler."""
    from gguf import GGUFReader, GGUFValueType, GGUFWriter
    from gguf.scripts.gguf_new_metadata import MetadataDetails, copy_with_new_metadata

    def tensor_digest(reader: GGUFReader) -> str:
        digest = hashlib.sha256()
        for tensor in reader.tensors:
            digest.update(tensor.name.encode() + b"\0")
            digest.update(memoryview(tensor.data).cast("B"))
        return digest.hexdigest()

    reader = GGUFReader(gguf_path, mode="r")
    arch = reader.get_field("general.architecture").contents()
    if arch != "qwen35":
        raise ValueError(f"Beklenen mimari qwen35, gelen: {arch}")

    orig_digest = tensor_digest(reader)
    orig_tmpl_field = reader.get_field("tokenizer.chat_template")
    orig_tmpl = orig_tmpl_field.contents() if orig_tmpl_field is not None else ""
    sysone_tmpl = template_path.read_text(encoding="utf-8")

    metadata: dict[str, Any] = {
        "qwen35.decision.type": MetadataDetails(GGUFValueType.STRING, "pplx-decider"),
        "qwen35.attention.causal": MetadataDetails(GGUFValueType.BOOL, False),
        "tokenizer.chat_template": MetadataDetails(
            GGUFValueType.STRING,
            [
                {"name": "default", "template": orig_tmpl},
                {"name": "systemone", "template": sysone_tmpl},
            ],
        ),
    }

    tmp = gguf_path.with_suffix(".gguf.graft")
    if tmp.exists():
        tmp.unlink()
    writer = GGUFWriter(tmp, arch="qwen35", endianess=reader.endianess)
    try:
        copy_with_new_metadata(reader, writer, metadata, [])
        del writer
        new_digest = tensor_digest(GGUFReader(tmp, mode="r"))
        if new_digest != orig_digest:
            raise RuntimeError(f"Tensör SHA-256 değişti! {orig_digest} != {new_digest}")
        del reader
        tmp.replace(gguf_path)
        print(f"[graft] {gguf_path.name}: /v1/systemone + attention.causal=false eklendi (tensor sha256={orig_digest[:16]}...)", flush=True)
        return orig_digest
    finally:
        if tmp.exists():
            tmp.unlink()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--prefix", type=str, default="megazeka-decision-pro-v1")
    ap.add_argument("--quants", type=str, default="Q8_0,Q4_K_M", help="Üretilecek nicemlemeler (BF16 her zaman ara/isteğe bağlı üretilir)")
    ap.add_argument("--keep-bf16", action="store_true", help="BF16 GGUF dosyasını da sakla (~10 GB)")
    ap.add_argument("--export-mmproj", action="store_true", help="Vision projector mmproj-BF16.gguf da üret")
    ap.add_argument("--template", type=Path, default=SCRIPT_DIR / "tdecision_systemone.jinja")
    ap.add_argument("--llama-cpp-dir", type=Path, default=Path("/content/llama.cpp"))
    ap.add_argument("--llama-cpp-repo", type=str, default="https://github.com/ggml-org/llama.cpp.git")
    ap.add_argument("--config", type=Path, default=None)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    quants = [q.strip().upper() for q in args.quants.split(",") if q.strip()]
    need_quantize = any(q not in ("BF16", "F16") for q in quants)
    convert_script, quant_bin = ensure_llama_cpp(args.llama_cpp_dir, args.llama_cpp_repo, build_quantize=need_quantize)
    gguf_py_dir = args.llama_cpp_dir / "gguf-py"
    if gguf_py_dir.exists() and str(gguf_py_dir) not in sys.path:
        sys.path.insert(0, str(gguf_py_dir))

    bf16_path = args.out_dir / f"{args.prefix}-BF16.gguf"
    print(f"[gguf] BF16 dönüşümü: {args.model_dir} -> {bf16_path}", flush=True)
    convert_cmd = [sys.executable, str(convert_script), str(args.model_dir), "--outfile", str(bf16_path), "--outtype", "bf16"]
    cfg_path = args.model_dir / "config.json"
    if cfg_path.exists():
        try:
            cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
            mtp_layers = cfg_data.get("mtp_num_hidden_layers")
            if mtp_layers is None and isinstance(cfg_data.get("text_config"), dict):
                mtp_layers = cfg_data["text_config"].get("mtp_num_hidden_layers")
            if mtp_layers == 0:
                convert_cmd.append("--no-mtp")
                print("[gguf] config.json mtp_num_hidden_layers=0 -> --no-mtp eklendi.", flush=True)
        except Exception:
            pass
    run_cmd(convert_cmd)

    # BF16'ya /v1/systemone metadata'sını graft et (böylece quantize edilen tüm dosyalar otomatik devralır!)
    if args.template.exists():
        try:
            graft_systemone_metadata(bf16_path, args.template)
        except Exception as exc:
            print(f"[uyarı] Metadata graft başarısız (GGUF yine de tdecision_adapter/completion ile çalışır): {exc}", flush=True)

    produced: list[dict[str, Any]] = []
    if "BF16" in quants or args.keep_bf16:
        produced.append({"quant": "BF16", "path": str(bf16_path), "bytes": bf16_path.stat().st_size, "sha256": sha256_file(bf16_path)})

    for q in quants:
        if q == "BF16":
            continue
        q_path = args.out_dir / f"{args.prefix}-{q}.gguf"
        assert quant_bin is not None
        print(f"[gguf] Nicemleme {q}: {q_path}", flush=True)
        run_cmd([str(quant_bin), str(bf16_path), str(q_path), q])
        produced.append({"quant": q, "path": str(q_path), "bytes": q_path.stat().st_size, "sha256": sha256_file(q_path)})

    # Üretilen GGUF'larda /v1/systemone + attention.causal metadata kontrolü
    try:
        from gguf import GGUFReader

        for item in produced:
            r = GGUFReader(item["path"], mode="r")
            dec_type = r.get_field("qwen35.decision.type")
            causal = r.get_field("qwen35.attention.causal")
            sys_tmpl = r.get_field("tokenizer.chat_template.systemone")
            item["meta_check"] = {
                "decision_type": dec_type.contents() if dec_type is not None else None,
                "attention_causal": causal.contents() if causal is not None else None,
                "has_systemone_template": sys_tmpl is not None,
            }
            print(f"[meta] {Path(item['path']).name}: {item['meta_check']}", flush=True)
    except Exception as exc:
        print(f"[uyarı] GGUF metadata doğrulaması atlandı: {exc}", flush=True)

    # BF16 saklanmayacaksa yer aç
    if "BF16" not in quants and not args.keep_bf16 and bf16_path.exists():
        bf16_path.unlink()
        print(f"[gguf] Geçici BF16 silindi: {bf16_path.name}", flush=True)

    if args.export_mmproj:
        mm_path = args.out_dir / f"mmproj-{args.prefix}-BF16.gguf"
        try:
            run_cmd([sys.executable, str(convert_script), str(args.model_dir), "--mmproj", "--outfile", str(mm_path), "--outtype", "bf16"])
            produced.append({"quant": "MMPROJ_BF16", "path": str(mm_path), "bytes": mm_path.stat().st_size, "sha256": sha256_file(mm_path)})
        except Exception as exc:
            print(f"[uyarı] mmproj üretimi atlandı: {exc}", flush=True)

    if args.config is not None and args.config.exists():
        shutil.copy2(args.config, args.out_dir / args.config.name)
    if args.template.exists():
        shutil.copy2(args.template, args.out_dir / "systemone.jinja")

    manifest = {
        "prefix": args.prefix,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "files": produced,
    }
    (args.out_dir / "gguf_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[gguf] Tamamlandı:", json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
