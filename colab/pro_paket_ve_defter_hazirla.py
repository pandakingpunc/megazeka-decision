"""Megazeka-Decision Pro v1 — Veri/kod paketi (`megazeka_decision_pro_bundle.tar.gz`)
ve Colab Web UI + Google Drive yedek L4 defteri (`megazeka_decision_pro_l4.ipynb`) üreteci.
"""

from __future__ import annotations

import json
import os
import tarfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DRIVE_ROOT = Path(os.environ.get("MEGAZEKA_DRIVE_ROOT", "."))
DRIVE_WORK = DRIVE_ROOT / "megazeka-decision-pro"
DRIVE_NOTEBOOKS = DRIVE_ROOT / "Colab Notebooks"


def build_bundle(out_tar: Path) -> None:
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    files_to_pack = [
        (PROJECT_ROOT / "data/processed_pro/train_pro_all_clean.jsonl", "data/train_pro_all_clean.jsonl"),
        (PROJECT_ROOT / "data/processed_pro/train_pro_strict_cc.jsonl", "data/train_pro_strict_cc.jsonl"),
        (PROJECT_ROOT / "data/processed_pro/val.jsonl", "data/val.jsonl"),
        (PROJECT_ROOT / "data/processed_pro/test_in.jsonl", "data/test_in.jsonl"),
        (PROJECT_ROOT / "eval/kor_test.jsonl", "eval/kor_test.jsonl"),
        (PROJECT_ROOT / "eval/simetri_test.jsonl", "eval/simetri_test.jsonl"),
        (PROJECT_ROOT / "colab/pro_v1_calistir.py", "pro_v1_calistir.py"),
    ]
    for p in sorted((PROJECT_ROOT / "training").iterdir()):
        if p.is_file() and p.suffix in (".py", ".jinja"):
            files_to_pack.append((p, f"training/{p.name}"))

    with tarfile.open(out_tar, "w:gz") as tf:
        for src, arcname in files_to_pack:
            if not src.exists():
                raise FileNotFoundError(f"Eksik dosya: {src}")
            tf.add(src, arcname=arcname)
    sz = out_tar.stat().st_size / (1024 * 1024)
    print(f"[bundle] {out_tar} ({sz:.2f} MB, {len(files_to_pack)} dosya)")


def make_code_cell(src: str) -> dict:
    lines = [ln + "\n" for ln in src.rstrip("\n").splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": lines}


def make_md_cell(src: str) -> dict:
    lines = [ln + "\n" for ln in src.rstrip("\n").splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {"cell_type": "markdown", "metadata": {}, "source": lines}


def build_notebook() -> dict:
    c0 = make_md_cell(
        "# Megazeka-Decision Pro v1 (`t-tech/T-Decision-1-4B`, L4 `bf16`)\n"
        "- Taban: `t-tech/T-Decision-1-4B` (5,17B, Qwen3.5-4B, `is_causal=False`, Apache 2.0, Decision Index 0.4.1 Full `58,00`)\n"
        "- Veri: `train_pro_all_clean.jsonl` (14.662 satır = 14.422 + 240 yeni zayıf alan Türkçe takviyesi, 0 CC BY-SA, 0 sızıntı)\n"
        "- Aşamalar: 0) `fla-core==0.6.2` -> 1) Taban ölçüm -> 2) 2 epoch `bf16` LoRA (`r=32`, `lr=5e-5`, `ozgun_w=2.5`) + CPU merge -> 3) Val kalibrasyon + kör/simetri ölçüm -> 4) GGUF (`Q8_0`/`Q4_K_M`/`mmproj-BF16` + `/v1/systemone`)\n"
        "- Canlı log ve tüm çıktılar `/content/drive/MyDrive/megazeka-decision-pro/` altına yazılır."
    )

    c1 = make_code_cell(
        """# @title 1) GPU (L4 / A100 / G4 / H100 bf16) doğrula
import subprocess, torch

assert torch.cuda.is_available(), "CUDA GPU yok! Çalışma zamanı türünü L4 GPU yapın."
gpu_name = torch.cuda.get_device_name(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
bf16_ok = torch.cuda.is_bf16_supported()
print(f"GPU: {gpu_name} | VRAM: {vram_gb:.1f} GB | bf16: {bf16_ok}")
subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], check=True)

if "T4" in gpu_name or not bf16_ok:
    raise RuntimeError(f"Beklenen bf16 GPU (L4/A100/G4/H100) değil: {gpu_name}. T4'e düşüldü — bağlantıyı kesip L4 seçin!")
print("OK: bf16 GPU doğrulandı.")
"""
    )

    c2 = make_code_cell(
        """# @title 2) Google Drive bağla, paketi aç ve Pro v1 boru hattını başlat (canlı log Drive'da)
import os, pathlib, subprocess, sys, tarfile
from google.colab import drive

drive.mount('/content/drive', force_remount=False)
DRIVE_DIR = pathlib.Path("/content/drive/MyDrive/megazeka-decision-pro")
BUNDLE = DRIVE_DIR / "megazeka_decision_pro_bundle.tar.gz"
assert BUNDLE.exists() and BUNDLE.stat().st_size > 0, f"Paket bulunamadı: {BUNDLE}"

WORK = pathlib.Path("/content/work_pro")
WORK.mkdir(parents=True, exist_ok=True)
with tarfile.open(BUNDLE, "r:gz") as tf:
    tf.extractall(WORK)
print(f"OK: Paket açıldı ({BUNDLE.stat().st_size/(1024*1024):.2f} MB) -> {WORK}")

env = {**os.environ, "PRO_WORK_DIR": str(WORK), "PYTHONUNBUFFERED": "1"}
subprocess.run([sys.executable, str(WORK / "pro_v1_calistir.py")], env=env, check=True)
"""
    )

    return {
        "nbformat": 4,
        "nbformat_minor": 0,
        "metadata": {
            "colab": {"provenance": [], "gpuType": "L4", "machine_shape": "hm"},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "cells": [c0, c1, c2],
    }


def main() -> None:
    local_nb = PROJECT_ROOT / "colab" / "megazeka_decision_pro_l4.ipynb"
    nb_txt = json.dumps(build_notebook(), ensure_ascii=False, indent=1) + "\n"
    local_nb.write_text(nb_txt, encoding="utf-8", newline="\n")
    print(f"[nb] Yerel kopya: {local_nb}")

    local_bundle = PROJECT_ROOT / "artifacts" / "megazeka_decision_pro_bundle.tar.gz"
    build_bundle(local_bundle)

    if DRIVE_ROOT.exists():
        DRIVE_WORK.mkdir(parents=True, exist_ok=True)
        drive_bundle = DRIVE_WORK / "megazeka_decision_pro_bundle.tar.gz"
        drive_bundle.write_bytes(local_bundle.read_bytes())
        print(f"[bundle] Drive kopyasi: {drive_bundle}")
        drive_nb = DRIVE_NOTEBOOKS / "megazeka_decision_pro_l4.ipynb"
        drive_nb.write_text(nb_txt, encoding="utf-8", newline="\n")
        print(f"[nb] Drive kopyasi: {drive_nb}")
    else:
        print(f"[uyari] {DRIVE_ROOT} bulunamadı; yalnız yerel kopyalar yazıldı.")


if __name__ == "__main__":
    main()
