"""Megazeka-Decision Flash — flash-linear-attention (Triton) hızlandırmalı Aşama 2 -> 3 -> 4 koşusu.

Aşama 1 (`baz_decider2b.json`) tamamlanıp Drive'a kaydedildiği için doğrudan:
  0) `flash-linear-attention` (+ binary wheel varsa `causal-conv1d`) kurulumu
  1) Aşama 2: `egit_flash.py` (3 epoch, bf16 LoRA r=32, merge, --log-every 10)
  2) Aşama 3: `degerlendir.py --fit-temp` (val kalibrasyonu + test_in/kor/simetri)
  3) Aşama 4: `export_gguf.py` (F16/Q8_0/Q4_K_M + parity)
  4) `DONE.json`
Canlı log her satırda aç-yaz-kapat ile `run_fast.log`'a yazılır (Drive FUSE senkronu için).
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone

WORK = pathlib.Path("/content/work")
DRIVE_DIR = pathlib.Path("/content/drive/MyDrive/megazeka-decision-flash")
DRIVE_OUT = DRIVE_DIR / "outputs"
DRIVE_OUT.mkdir(parents=True, exist_ok=True)
LOG_PATH = DRIVE_DIR / "run_fast.log"

TRAIN_FILE = WORK / "data/train_all_clean.jsonl"
VAL_FILE = WORK / "data/val.jsonl"
TEST_IN = WORK / "data/test_in.jsonl"
KOR_FILE = WORK / "eval/kor_test.jsonl"
SIM_FILE = WORK / "eval/simetri_test.jsonl"
BASE_MODEL = "Mapika/decider-2b"


def append_log(text: str) -> None:
    """Drive FUSE'un buluta anlık yazması için kısa aç-yaz-kapat kullanır."""
    with LOG_PATH.open("a", encoding="utf-8") as lf:
        lf.write(text)
        lf.flush()
        os.fsync(lf.fileno())


def log_line(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    line = f"[{ts} UTC] {msg}\n"
    sys.stdout.write(line)
    sys.stdout.flush()
    append_log(line)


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
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )
    assert proc.stdout is not None
    buf: list[str] = []
    last_flush = time.time()
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        buf.append(line)
        now = time.time()
        if len(buf) >= 5 or (now - last_flush) >= 15.0 or "step " in line or "[epoch" in line or "[val" in line or "[best]" in line:
            append_log("".join(buf))
            buf.clear()
            last_flush = now
    if buf:
        append_log("".join(buf))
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


def install_fast_kernels() -> None:
    log_line("0) fla-core + flash-linear-attention (Triton, --no-deps) kuruluyor...")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "einops", "packaging"], capture_output=True, text=True)
    r1 = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--force-reinstall", "fla-core==0.6.2", "flash-linear-attention==0.6.2"],
        capture_output=True,
        text=True,
    )
    log_line(f"   fla-core + flash-linear-attention pip rc={r1.returncode}")
    if r1.returncode != 0:
        log_line("   fla stderr: " + r1.stderr[-500:])

    # fla.ops.gated_delta_rule gercekten import edilip transformers Qwen3.5 tarafindan kullaniliyor mu test et
    fla_test = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import triton, fla; "
                "from fla.ops.gated_delta_rule import chunk_gated_delta_rule; "
                "import transformers.models.qwen3_5.modeling_qwen3_5 as m; "
                "print('FLA_IMPORT_OK triton=', triton.__version__, 'fla_ver=', getattr(fla,'__version__','?'), 'qwen_chunk_fn=', getattr(m, 'chunk_gated_delta_rule', None))"
            ),
        ],
        capture_output=True,
        text=True,
    )
    if fla_test.returncode == 0:
        log_line("   " + fla_test.stdout.strip())
    else:
        log_line("   [uyari] fla import basarisiz -> kaldiriliyor: " + (fla_test.stderr or fla_test.stdout)[-600:])
        subprocess.run([sys.executable, "-m", "pip", "uninstall", "-q", "-y", "flash-linear-attention", "fla-core"], capture_output=True, text=True)

    chk = subprocess.run(
        [
            sys.executable,
            "-c",
            "import torch, transformers, importlib.util; print('torch=', torch.__version__, 'transformers=', transformers.__version__, 'fla=', bool(importlib.util.find_spec('fla')), 'fla_ops=', bool(importlib.util.find_spec('fla.ops.gated_delta_rule')))",
        ],
        capture_output=True,
        text=True,
    )
    log_line("   kernel kontrol: " + chk.stdout.strip())


def main() -> None:
    LOG_PATH.write_text("", encoding="utf-8")
    log_line("Megazeka-Decision Flash HIZLI Aşama 2->3->4 başlatıldı.")
    install_fast_kernels()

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
            "--epochs", "3",
            "--r", "32",
            "--lora-alpha", "64",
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
            "--log-every", "10",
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
    log_line("TUM ASAMALAR TAMAMLANDI! DONE.json yazildi.")


if __name__ == "__main__":
    main()
