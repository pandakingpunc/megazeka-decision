"""Megazeka-Decision Flash — Colab Web UI + Google Drive yedek L4 defteri ve paketi üretici.

- Veri (`train_all_clean.jsonl`, `val.jsonl`, `test_in.jsonl`, `kor_test.jsonl`, `simetri_test.jsonl`)
  ve `training/*.py` dosyalarını `megazeka_decision_bundle.tar.gz` içine paketler.
- Paket dosyasını `G:/Drive'ım/megazeka-decision-flash/` altına kopyalar.
- Tek tıkla L4 (bf16) üzerinde çalışan, canlı logu ve tüm çıktıları aşama aşama Drive'a yazan
  `megazeka_decision_flash_l4.ipynb` defterini hem repoya (`colab/`) hem de
  `G:/Drive'ım/Colab Notebooks/` içine yazar.
"""

from __future__ import annotations

import json
import shutil
import tarfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DRIVE_ROOT = Path(r"G:\Drive'ım")
DRIVE_WORK = DRIVE_ROOT / "megazeka-decision-flash"
DRIVE_NOTEBOOKS = DRIVE_ROOT / "Colab Notebooks"


def build_bundle(out_tar: Path) -> None:
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    files_to_pack = [
        (PROJECT_ROOT / "data/processed/train_all_clean.jsonl", "data/train_all_clean.jsonl"),
        (PROJECT_ROOT / "data/processed/train_strict_cc.jsonl", "data/train_strict_cc.jsonl"),
        (PROJECT_ROOT / "data/processed/val.jsonl", "data/val.jsonl"),
        (PROJECT_ROOT / "data/processed/test_in.jsonl", "data/test_in.jsonl"),
        (PROJECT_ROOT / "eval/kor_test.jsonl", "eval/kor_test.jsonl"),
        (PROJECT_ROOT / "eval/simetri_test.jsonl", "eval/simetri_test.jsonl"),
    ]
    for py in sorted((PROJECT_ROOT / "training").glob("*.py")):
        files_to_pack.append((py, f"training/{py.name}"))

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
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def make_md_cell(src: str) -> dict:
    lines = [ln + "\n" for ln in src.rstrip("\n").splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": lines,
    }


def build_notebook() -> dict:
    c0 = make_md_cell(
        "# Megazeka-Decision Flash (`Mapika/decider-2b`, L4 `bf16`)\n"
        "- Taban: `Mapika/decider-2b` (`Qwen3.5-2B-Base`, 1,88B, Apache 2.0)\n"
        "- Aşamalar: 1) Baz Türkçe ölçüm → 2) 3 epoch `bf16` LoRA (`r=32`) + merge → 3) Yalnız `val` sıcaklık kalibrasyonu + kör/simetri ölçüm → 4) GGUF (`F16`/`Q8_0`/`Q4_K_M`) + parity\n"
        "- Canlı log ve tüm çıktılar `/content/drive/MyDrive/megazeka-decision-flash/` altına anlık yazılır."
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

    c1b = make_code_cell(
        """# @title 2) Google Drive bağla ve veri paketini doğrula
from pathlib import Path
from google.colab import drive

drive.mount('/content/drive', force_remount=False)
DRIVE_DIR = Path("/content/drive/MyDrive/megazeka-decision-flash")
BUNDLE = DRIVE_DIR / "megazeka_decision_bundle.tar.gz"
assert BUNDLE.exists() and BUNDLE.stat().st_size > 0, f"Paket bulunamadı: {BUNDLE}"
print(f"OK: {BUNDLE} ({BUNDLE.stat().st_size / (1024*1024):.2f} MB)")
"""
    )

    c2 = make_code_cell(
        """# @title 3) Paketi aç ve bağımlılıkları (Qwen3.5 uyumlu transformers + peft) doğrula/kur
import importlib, pathlib, subprocess, sys, tarfile

WORK = pathlib.Path("/content/work")
WORK.mkdir(parents=True, exist_ok=True)
BUNDLE = pathlib.Path("/content/drive/MyDrive/megazeka-decision-flash/megazeka_decision_bundle.tar.gz")

with tarfile.open(BUNDLE, "r:gz") as tf:
    tf.extractall(WORK)

(WORK / "reports").mkdir(parents=True, exist_ok=True)
(WORK / "outputs").mkdir(parents=True, exist_ok=True)
print("Açılan klasörler:", sorted(p.name for p in WORK.iterdir()))

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers", "peft", "accelerate", "safetensors", "numpy"], check=True)
importlib.invalidate_caches()

# Qwen3.5 mimari doğrulaması (yeni alt süreçte)
check_code = (
    "import torch, transformers, peft; "
    "from transformers import AutoConfig; "
    "cfg = AutoConfig.from_pretrained('Mapika/decider-2b'); "
    "print('OK:', torch.__version__, 'transformers=', transformers.__version__, 'peft=', peft.__version__, 'model_type=', cfg.model_type)"
)
subprocess.run([sys.executable, "-c", check_code], check=True)
"""
    )

    c3 = make_code_cell(
        """# @title 4) Tüm boru hattını çalıştır (Baz ölçüm -> L4 bf16 LoRA -> Kalibrasyon -> GGUF) — canlı log Drive'a akar
import json, os, pathlib, shutil, subprocess, sys, time
from datetime import datetime, timezone

WORK = pathlib.Path("/content/work")
DRIVE_OUT = pathlib.Path("/content/drive/MyDrive/megazeka-decision-flash/outputs")
DRIVE_OUT.mkdir(parents=True, exist_ok=True)
LOG_PATH = pathlib.Path("/content/drive/MyDrive/megazeka-decision-flash/run.log")

TRAIN_FILE = WORK / "data/train_all_clean.jsonl"
VAL_FILE = WORK / "data/val.jsonl"
TEST_IN = WORK / "data/test_in.jsonl"
KOR_FILE = WORK / "eval/kor_test.jsonl"
SIM_FILE = WORK / "eval/simetri_test.jsonl"
BASE_MODEL = "Mapika/decider-2b"
EPOCHS = "3"
RANK = "32"
ALPHA = "64"
EXPORT_GGUF = True


def log_line(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    line = f"[{ts} UTC] {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as lf:
        lf.write(line + "\\n")
        lf.flush()
        os.fsync(lf.fileno())


def run_stage(name: str, cmd: list[str]) -> None:
    log_line(f"=== BASLIYOR: {name} ===")
    log_line("CMD: " + " ".join(cmd))
    t0 = time.time()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    with LOG_PATH.open("a", encoding="utf-8") as lf:
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lf.write(line)
            lf.flush()
    rc = proc.wait()
    dur = time.time() - t0
    if rc != 0:
        log_line(f"!!! HATA: {name} exit={rc} ({dur:.1f}s)")
        raise RuntimeError(f"{name} başarısız (exit={rc})")
    log_line(f"=== TAMAMLANDI: {name} ({dur:.1f}s) ===")


def sync_to_drive(src: pathlib.Path, dst: pathlib.Path) -> None:
    if src.is_dir():
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    log_line(f"[drive] kopyalandi -> {dst}")


# Temiz log başlat
LOG_PATH.write_text("", encoding="utf-8")
log_line("Megazeka-Decision Flash L4 boru hatti baslatildi.")

# AŞAMA 1: Baz Mapika/decider-2b sıfır-atış Türkçe ölçüm
baz_json = WORK / "reports/baz_decider2b.json"
run_stage(
    "Asama 1: Baz Mapika/decider-2b sifir-atis Turkce olcum",
    [
        sys.executable, str(WORK / "training/degerlendir.py"),
        "--model", BASE_MODEL,
        "--val", str(VAL_FILE),
        "--test-in", str(TEST_IN),
        "--kor", str(KOR_FILE),
        "--simetri", str(SIM_FILE),
        "--score-mode", "isolated",
        "--out-json", str(baz_json),
    ],
)
sync_to_drive(baz_json, DRIVE_OUT / "reports/baz_decider2b.json")

# AŞAMA 2: L4 bf16 LoRA eğitimi + merge
flash_dir = WORK / "outputs/flash_v1"
run_stage(
    "Asama 2: egit_flash.py L4 bf16 LoRA egitimi + merge",
    [
        sys.executable, str(WORK / "training/egit_flash.py"),
        "--model", BASE_MODEL,
        "--train", str(TRAIN_FILE),
        "--val", str(VAL_FILE),
        "--out-dir", str(flash_dir),
        "--epochs", EPOCHS,
        "--r", RANK,
        "--lora-alpha", ALPHA,
        "--lora-dropout", "0.05",
        "--max-qs-per-pack", "6",
        "--score-mode", "both",
        "--max-ctx-tokens", "2560",
        "--max-options", "32",
        "--max-tokens-per-microbatch", "4096",
        "--grad-accum", "4",
        "--lr", "1e-4",
        "--warmup-ratio", "0.05",
        "--grad-clip", "1.0",
        "--brier-w", "0.25",
    ],
)
sync_to_drive(flash_dir / "lora_best", DRIVE_OUT / "flash_v1/lora_best")
sync_to_drive(flash_dir / "train_history.json", DRIVE_OUT / "flash_v1/train_history.json")

# AŞAMA 3: Yalnız val sıcaklık kalibrasyonu + test_in / kor / simetri ölçümü
flash_json = WORK / "reports/flash_v1.json"
cal_cfg = flash_dir / "decider_config.json"
run_stage(
    "Asama 3: Val sicaklik kalibrasyonu + kor/simetri olcum",
    [
        sys.executable, str(WORK / "training/degerlendir.py"),
        "--model", str(flash_dir / "merged_bf16"),
        "--val", str(VAL_FILE),
        "--test-in", str(TEST_IN),
        "--kor", str(KOR_FILE),
        "--simetri", str(SIM_FILE),
        "--score-mode", "isolated",
        "--fit-temp",
        "--write-config", str(cal_cfg),
        "--out-json", str(flash_json),
    ],
)
shutil.copy2(cal_cfg, flash_dir / "merged_bf16/decider_config.json")
sync_to_drive(cal_cfg, DRIVE_OUT / "flash_v1/decider_config.json")
sync_to_drive(flash_json, DRIVE_OUT / "reports/flash_v1.json")

# AŞAMA 4: GGUF (F16 / Q8_0 / Q4_K_M) + parity kontrolü
gguf_ok = False
if EXPORT_GGUF:
    gguf_dir = WORK / "outputs/gguf"
    try:
        run_stage(
            "Asama 4: GGUF (F16/Q8_0/Q4_K_M) donusturme ve parity",
            [
                sys.executable, str(WORK / "training/export_gguf.py"),
                "--model-dir", str(flash_dir / "merged_bf16"),
                "--out-dir", str(gguf_dir),
                "--prefix", "megazeka-decision-flash-v1",
                "--quants", "F16,Q8_0,Q4_K_M",
                "--config", str(cal_cfg),
                "--verify-parity",
            ],
        )
        sync_to_drive(gguf_dir, DRIVE_OUT / "gguf")
        gguf_ok = True
    except Exception as exc:
        log_line(f"[uyari] GGUF asamasinda hata oldu (ama LoRA + raporlar Drive'da guvende!): {exc}")

done_info = {
    "status": "done",
    "gguf_ok": gguf_ok,
    "finished_at": datetime.now(timezone.utc).isoformat(),
}
(DRIVE_OUT / "DONE.json").write_text(json.dumps(done_info, ensure_ascii=False, indent=2), encoding="utf-8")
log_line("TUM ASAMALAR TAMAMLANDI! DONE.json yazildi. Artık calisma zamanini kesebilirsiniz.")
"""
    )

    return {
        "nbformat": 4,
        "nbformat_minor": 0,
        "metadata": {
            "colab": {
                "provenance": [],
                "gpuType": "L4",
                "machine_shape": "hm",
            },
            "kernelspec": {
                "name": "python3",
                "display_name": "Python 3",
            },
            "language_info": {
                "name": "python",
            },
            "accelerator": "GPU",
        },
        "cells": [c0, c1, c1b, c2, c3],
    }


def main() -> None:
    local_nb = PROJECT_ROOT / "colab" / "megazeka_decision_flash_l4.ipynb"
    nb = build_notebook()
    nb_txt = json.dumps(nb, ensure_ascii=False, indent=1) + "\n"
    local_nb.write_text(nb_txt, encoding="utf-8", newline="\n")
    print(f"[nb] Yerel kopya: {local_nb}")

    if DRIVE_ROOT.exists():
        DRIVE_WORK.mkdir(parents=True, exist_ok=True)
        build_bundle(DRIVE_WORK / "megazeka_decision_bundle.tar.gz")
        drive_nb = DRIVE_NOTEBOOKS / "megazeka_decision_flash_l4.ipynb"
        drive_nb.write_text(nb_txt, encoding="utf-8", newline="\n")
        print(f"[nb] Drive kopyasi: {drive_nb}")
    else:
        print(f"[uyari] {DRIVE_ROOT} bulunamadı; yalnız yerel defter yazıldı.")


if __name__ == "__main__":
    main()
