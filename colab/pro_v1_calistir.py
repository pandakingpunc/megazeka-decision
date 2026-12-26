"""Megazeka-Decision Pro v1 — Colab L4 (22 GB, bf16) tam otomatik uçtan uca yürütücü.

Hem `colab` CLI (yerel `/content/work_pro` -> `/content/pro_outputs`) hem de
Google Drive bağlı tarayıcı yedeği (`/content/drive/MyDrive/megazeka-decision-pro`)
ile %100 uyumludur.

Aşamalar:
  0) `fla-core==0.6.2` + `flash-linear-attention==0.6.2` (Triton GatedDeltaNet hızlandırma)
  1) Taban ölçüm: `t-tech/T-Decision-1-4B` -> `reports/baz_tdecision4b.json`
  2) Eğitim + Merge: `egit_pro.py` (bf16 LoRA r=32, 2 epoch, lr=5e-5, ozgun_weight=2.5)
  3) Değerlendirme + val kalibrasyon: `degerlendir_pro.py` -> `reports/pro_v1.json`
  4) GGUF ihracı: `export_gguf_pro.py` (`Q8_0`, `Q4_K_M`, `mmproj-BF16` + `/v1/systemone` metadata)
  5) `DONE_PRO.json`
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

WORK = pathlib.Path(os.environ.get("PRO_WORK_DIR", "/content/work_pro"))
DRIVE_ROOT = pathlib.Path("/content/drive/MyDrive/megazeka-decision-pro")
USE_DRIVE = pathlib.Path("/content/drive/MyDrive").exists()
OUT_ROOT = (DRIVE_ROOT / "outputs") if USE_DRIVE else (WORK / "outputs_final")
OUT_ROOT.mkdir(parents=True, exist_ok=True)
LOG_PATH = (DRIVE_ROOT / "run_pro.log") if USE_DRIVE else (WORK / "run_pro.log")
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

TRAIN_FILE = WORK / "data/train_pro_all_clean.jsonl"
VAL_FILE = WORK / "data/val.jsonl"
TEST_IN = WORK / "data/test_in.jsonl"
KOR_FILE = WORK / "eval/kor_test.jsonl"
SIM_FILE = WORK / "eval/simetri_test.jsonl"
BASE_MODEL = os.environ.get("PRO_BASE_MODEL", "t-tech/T-Decision-1-4B")
EPOCHS = os.environ.get("PRO_EPOCHS", "2")
LR = os.environ.get("PRO_LR", "5e-5")
OZGUN_W = os.environ.get("PRO_OZGUN_WEIGHT", "2.5")


def append_log(text: str) -> None:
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
        if (
            len(buf) >= 5
            or (now - last_flush) >= 15.0
            or "step " in line
            or "[epoch" in line
            or "[val" in line
            or "[best]" in line
            or "[HAM" in line
        ):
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


def sync_out(src: pathlib.Path, rel: str) -> None:
    dst = OUT_ROOT / rel
    if src.resolve() == dst.resolve():
        return
    if src.is_dir():
        if dst.exists():
            shutil.rmtree(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, dst)
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    log_line(f"[sync] kopyalandi -> {dst}")


def install_deps() -> None:
    log_line("0) Bagimliliklar (transformers>=5.27, peft, accelerate, einops, fla-core==0.6.2, flash-linear-attention==0.6.2) kuruluyor...")
    r0 = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "-U", "transformers", "peft", "accelerate", "einops", "packaging", "safetensors"],
        capture_output=True,
        text=True,
    )
    log_line(f"   transformers/peft upgrade rc={r0.returncode}")
    r1 = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--force-reinstall", "fla-core==0.6.2", "flash-linear-attention==0.6.2"],
        capture_output=True,
        text=True,
    )
    log_line(f"   fla-core pip rc={r1.returncode}")
    fla_test = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import torch, transformers, triton, fla; "
                "from fla.ops.gated_delta_rule import chunk_gated_delta_rule; "
                "import transformers.models.qwen3_5.modeling_qwen3_5 as m; "
                "print('OK gpu=', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU', "
                "'torch=', torch.__version__, 'tf=', transformers.__version__, 'triton=', triton.__version__, "
                "'chunk_fn=', getattr(m, 'chunk_gated_delta_rule', None), 'fla_avail=', getattr(m, 'is_flash_linear_attention_available', lambda: None)())"
            ),
        ],
        capture_output=True,
        text=True,
    )
    if fla_test.returncode == 0:
        log_line("   " + fla_test.stdout.strip())
    else:
        log_line("   [uyari] fla import basarisiz -> kaldiriliyor: " + (fla_test.stderr or fla_test.stdout)[-500:])
        subprocess.run([sys.executable, "-m", "pip", "uninstall", "-q", "-y", "flash-linear-attention", "fla-core"], capture_output=True, text=True)


def main() -> None:
    LOG_PATH.write_text("", encoding="utf-8")
    log_line(f"Megazeka-Decision Pro v1 basladi | base={BASE_MODEL} | use_drive={USE_DRIVE} | out={OUT_ROOT}")
    install_deps()

    reports_dir = WORK / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    pro_dir = WORK / "outputs/pro_v1"

    # AŞAMA 1: Taban model ölçümü (gerçek bidirectional is_causal=False ile)
    baz_json = reports_dir / "baz_tdecision4b.json"
    drive_baz = OUT_ROOT / "reports/baz_tdecision4b.json"
    if drive_baz.exists():
        log_line(f"Asama 1 atlandi (mevcut): {drive_baz}")
    else:
        run_stage(
            "Asama 1: Taban t-tech/T-Decision-1-4B olcumu (bidirectional)",
            [
                sys.executable, str(WORK / "training/degerlendir_pro.py"),
                "--model", BASE_MODEL,
                "--val", str(VAL_FILE),
                "--test-in", str(TEST_IN),
                "--kor", str(KOR_FILE),
                "--simetri", str(SIM_FILE),
                "--max-seq-tokens", "2560",
                "--max-options", "32",
                "--eval-batch-tokens", "6144",
                "--max-batch-size", "8",
                "--out-json", str(baz_json),
            ],
        )
        sync_out(baz_json, "reports/baz_tdecision4b.json")

    # AŞAMA 2: L4 bf16 LoRA eğitimi + CPU bf16 merge
    run_stage(
        "Asama 2: egit_pro.py L4 bf16 LoRA egitimi + merge",
        [
            sys.executable, str(WORK / "training/egit_pro.py"),
            "--model", BASE_MODEL,
            "--train", str(TRAIN_FILE),
            "--val", str(VAL_FILE),
            "--out-dir", str(pro_dir),
            "--epochs", EPOCHS,
            "--r", "32",
            "--lora-alpha", "64",
            "--lora-dropout", "0.05",
            "--max-seq-tokens", "2560",
            "--max-options", "32",
            "--max-tokens-per-microbatch", "4096",
            "--max-batch-size", "6",
            "--grad-accum", "4",
            "--lr", LR,
            "--warmup-ratio", "0.05",
            "--grad-clip", "1.0",
            "--brier-w", "0.5",
            "--ozgun-weight", OZGUN_W,
            "--log-every", "20",
        ],
    )
    sync_out(pro_dir / "lora_best", "pro_v1/lora_best")
    sync_out(pro_dir / "train_history.json", "pro_v1/train_history.json")

    # AŞAMA 3: Yalnız val sıcaklık kalibrasyonu + test_in / kor / simetri ölçümü
    pro_json = reports_dir / "pro_v1.json"
    cal_cfg = pro_dir / "pro_config.json"
    run_stage(
        "Asama 3: Pro v1 olcum + val sicaklik kalibrasyonu",
        [
            sys.executable, str(WORK / "training/degerlendir_pro.py"),
            "--model", str(pro_dir / "merged_bf16"),
            "--val", str(VAL_FILE),
            "--test-in", str(TEST_IN),
            "--kor", str(KOR_FILE),
            "--simetri", str(SIM_FILE),
            "--max-seq-tokens", "2560",
            "--max-options", "32",
            "--eval-batch-tokens", "6144",
            "--max-batch-size", "8",
            "--fit-temp",
            "--write-config", str(cal_cfg),
            "--out-json", str(pro_json),
        ],
    )
    shutil.copy2(cal_cfg, pro_dir / "merged_bf16/pro_config.json")
    sync_out(cal_cfg, "pro_v1/pro_config.json")
    sync_out(pro_json, "reports/pro_v1.json")

    # AŞAMA 4: GGUF (Q8_0, Q4_K_M + mmproj-BF16 + /v1/systemone metadata)
    gguf_ok = False
    gguf_dir = WORK / "outputs/gguf_pro"
    try:
        run_stage(
            "Asama 4: GGUF (Q8_0/Q4_K_M + mmproj + /v1/systemone) ihraci",
            [
                sys.executable, str(WORK / "training/export_gguf_pro.py"),
                "--model-dir", str(pro_dir / "merged_bf16"),
                "--out-dir", str(gguf_dir),
                "--prefix", "megazeka-decision-pro-v1",
                "--quants", "Q8_0,Q4_K_M",
                "--export-mmproj",
                "--template", str(WORK / "training/tdecision_systemone.jinja"),
                "--config", str(cal_cfg),
            ],
        )
        sync_out(gguf_dir, "gguf_pro")
        gguf_ok = True
    except Exception as exc:
        log_line(f"[uyari] GGUF asamasinda hata oldu (ama LoRA + raporlar guvende!): {exc}")

    done = {
        "status": "done",
        "base_model": BASE_MODEL,
        "gguf_ok": gguf_ok,
        "finished_at": datetime.now(timezone.utc).isoformat(),
    }
    (OUT_ROOT / "DONE_PRO.json").write_text(json.dumps(done, ensure_ascii=False, indent=2), encoding="utf-8")
    log_line("TUM PRO V1 ASAMALARI TAMAMLANDI! DONE_PRO.json yazildi.")


if __name__ == "__main__":
    main()
