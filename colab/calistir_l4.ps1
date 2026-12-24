<#
.SYNOPSIS
    Megazeka-Decision Flash - Colab Pro L4 (24 GB, bf16) uctan uca egitim, kalibrasyon ve GGUF orkestrasyon betigi.
.DESCRIPTION
    Windows PowerShell 5.1 uyumlu colab CLI (google-colab-cli) akisi:
      1. colab usage kontrolu
      2. Veri + training betiklerini tek arsivde paketleme
      3. colab new -s megazeka-decision-flash --gpu L4 (try/finally ile VM kapatma garantisi)
      4. Paket kurulumu (transformers, peft, accelerate, safetensors, numpy)
      5. Asama 1: Baz Mapika/decider-2b sifir-atis Turkce olcum (reports/baz_decider2b.json)
      6. Asama 2: egit_flash.py L4 bf16 LoRA egitimi + merge
      7. Asama 3: degerlendir.py --fit-temp val kalibrasyonu + kor/simetri olcum (reports/flash_v1.json)
      8. Asama 4 (opsiyonel -ExportGGUF): export_gguf.py F16/Q8_0/Q4_K_M donusturme + parity
      9. Ciktilarin yerele indirilmesi (colab download)
.EXAMPLE
    .\colab\calistir_l4.ps1 -TrainMix all_clean -Epochs 3 -Rank 32
.EXAMPLE
    .\colab\calistir_l4.ps1 -StrictCC -Epochs 3 -Rank 32 -ExportGGUF
#>

[CmdletBinding()]
param(
    [ValidateSet("all_clean", "strict_cc")]
    [string]$TrainMix = "all_clean",

    [switch]$StrictCC,

    [int]$Epochs = 3,

    [int]$Rank = 32,

    [switch]$ExportGGUF,

    [switch]$KeepVM = $false,

    [string]$SessionName = "megazeka-decision-flash",

    [string]$BaseModel = "Mapika/decider-2b",

    [ValidateSet("L4", "A100", "G4", "H100", "T4")]
    [string]$Gpu = "L4"
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

if ($StrictCC) {
    $TrainMix = "strict_cc"
}

$LoraAlpha = $Rank * 2
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$LocalReportsDir = Join-Path $ProjectRoot "reports"
$LocalArtifactsDir = Join-Path $ProjectRoot "artifacts\flash_v1"
$LocalGgufDir = Join-Path $LocalArtifactsDir "gguf"
$RemoteWork = "/content/work"

function Invoke-Checked {
    param(
        [Parameter(Mandatory = $true)]
        [string]$FilePath,

        [Parameter(Mandatory = $false)]
        [string[]]$Arguments = @(),

        [Parameter(Mandatory = $false)]
        [string]$StepName = ""
    )
    if ($StepName) {
        Write-Host "`n==> $StepName" -ForegroundColor Cyan
    }
    Write-Host "[cmd] $FilePath $($Arguments -join ' ')" -ForegroundColor DarkGray
    & $FilePath @Arguments
    $code = $LASTEXITCODE
    if ($code -ne 0) {
        throw "Komut basarisiz oldu (exit=$code): $FilePath $($Arguments -join ' ')"
    }
}

function Invoke-ColabPython {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Code,

        [Parameter(Mandatory = $true)]
        [string]$StepName
    )
    Write-Host "`n==> $StepName" -ForegroundColor Cyan
    $tmpPy = Join-Path ([System.IO.Path]::GetTempPath()) ("megazeka_colab_" + [System.Guid]::NewGuid().ToString("N") + ".py")
    try {
        [System.IO.File]::WriteAllText($tmpPy, $Code, (New-Object System.Text.UTF8Encoding($false)))
        & colab exec -s $SessionName --timeout 0 -f $tmpPy
        $codeExit = $LASTEXITCODE
        if ($codeExit -ne 0) {
            throw "Colab exec basarisiz oldu (exit=$codeExit): $StepName"
        }
    }
    finally {
        if (Test-Path $tmpPy) {
            Remove-Item -Force $tmpPy -ErrorAction SilentlyContinue
        }
    }
}

# 0. On kontroller
if (-not (Get-Command colab -ErrorAction SilentlyContinue)) {
    throw "colab CLI bulunamadi. Kurulum: uv tool install google-colab-cli veya pip install google-colab-cli"
}

$TrainFileName = if ($TrainMix -eq "strict_cc") { "train_strict_cc.jsonl" } else { "train_all_clean.jsonl" }
$RequiredLocalFiles = @(
    (Join-Path $ProjectRoot "data\processed\$TrainFileName"),
    (Join-Path $ProjectRoot "data\processed\val.jsonl"),
    (Join-Path $ProjectRoot "data\processed\test_in.jsonl"),
    (Join-Path $ProjectRoot "eval\kor_test.jsonl"),
    (Join-Path $ProjectRoot "eval\simetri_test.jsonl"),
    (Join-Path $ProjectRoot "training\format_decider.py"),
    (Join-Path $ProjectRoot "training\egit_flash.py"),
    (Join-Path $ProjectRoot "training\degerlendir.py"),
    (Join-Path $ProjectRoot "training\export_gguf.py")
)

foreach ($rf in $RequiredLocalFiles) {
    if (-not (Test-Path $rf)) {
        throw "Gerekli dosya eksik: $rf"
    }
}

Write-Host "==========================================================" -ForegroundColor Green
Write-Host " Megazeka-Decision Flash - Colab Pro L4 Orkestrasyonu" -ForegroundColor Green
Write-Host "==========================================================" -ForegroundColor Green
Write-Host "Oturum     : $SessionName | GPU: $Gpu"
Write-Host "Taban Model: $BaseModel"
Write-Host "TrainMix   : $TrainMix ($TrainFileName)"
Write-Host "Epochs     : $Epochs | Rank: $Rank | Alpha: $LoraAlpha"
Write-Host "ExportGGUF : $ExportGGUF | KeepVM: $KeepVM"

# 1. Colab hesap kullanim kontrolu
Invoke-Checked -FilePath "colab" -Arguments @("usage") -StepName "Colab hesap kredi/kullanim kontrolu"

# 2. Veri ve egitim betiklerini tek arsivde paketle (VM acilmadan once)
$StageDir = Join-Path ([System.IO.Path]::GetTempPath()) ("megazeka_stage_" + [System.Guid]::NewGuid().ToString("N"))
$ArchivePath = ""
$RemoteArchive = ""

try {
    New-Item -ItemType Directory -Path (Join-Path $StageDir "data") -Force | Out-Null
    New-Item -ItemType Directory -Path (Join-Path $StageDir "eval") -Force | Out-Null
    New-Item -ItemType Directory -Path (Join-Path $StageDir "training") -Force | Out-Null

    Copy-Item (Join-Path $ProjectRoot "data\processed\$TrainFileName") (Join-Path $StageDir "data\$TrainFileName")
    Copy-Item (Join-Path $ProjectRoot "data\processed\val.jsonl") (Join-Path $StageDir "data\val.jsonl")
    Copy-Item (Join-Path $ProjectRoot "data\processed\test_in.jsonl") (Join-Path $StageDir "data\test_in.jsonl")
    Copy-Item (Join-Path $ProjectRoot "eval\kor_test.jsonl") (Join-Path $StageDir "eval\kor_test.jsonl")
    Copy-Item (Join-Path $ProjectRoot "eval\simetri_test.jsonl") (Join-Path $StageDir "eval\simetri_test.jsonl")
    Copy-Item (Join-Path $ProjectRoot "training\*.py") (Join-Path $StageDir "training\")

    if (Get-Command tar -ErrorAction SilentlyContinue) {
        $ArchivePath = "$StageDir.tar.gz"
        $RemoteArchive = "/content/megazeka_bundle.tar.gz"
        Invoke-Checked -FilePath "tar" -Arguments @("-czf", $ArchivePath, "-C", $StageDir, ".") -StepName "Veri ve betik arsivi olusturuluyor (tar.gz)"
    }
    else {
        $ArchivePath = "$StageDir.zip"
        $RemoteArchive = "/content/megazeka_bundle.zip"
        Write-Host "`n==> Veri ve betik arsivi olusturuluyor (zip)" -ForegroundColor Cyan
        Compress-Archive -Path (Join-Path $StageDir "*") -DestinationPath $ArchivePath -Force
    }

    $ArchiveSizeMb = [math]::Round((Get-Item $ArchivePath).Length / 1MB, 2)
    Write-Host "[paket] Hazir: $ArchivePath ($ArchiveSizeMb MB)"

    # 3. L4 GPU VM olusturma (try/finally ile her kosulda kapanma garantisi)
    $VmCreated = $false
    try {
        Invoke-Checked -FilePath "colab" -Arguments @("new", "-s", $SessionName, "--gpu", $Gpu) -StepName "Colab $Gpu GPU oturumu baslatiliyor"
        $VmCreated = $true

        # 4. Arsivi yukle
        Invoke-Checked -FilePath "colab" -Arguments @("upload", "-s", $SessionName, $ArchivePath, $RemoteArchive) -StepName "Veri ve betik paketi VM'e yukleniyor"

        # 5. Arsivi ac ve GPU'yu dogrula
        $UnpackPy = @"
import os, pathlib, subprocess, tarfile, zipfile

work = pathlib.Path("$RemoteWork")
work.mkdir(parents=True, exist_ok=True)
arc = pathlib.Path("$RemoteArchive")
if str(arc).endswith(".tar.gz"):
    with tarfile.open(arc, "r:gz") as tf:
        tf.extractall(work)
else:
    with zipfile.ZipFile(arc, "r") as zf:
        zf.extractall(work)

(work / "reports").mkdir(parents=True, exist_ok=True)
(work / "outputs").mkdir(parents=True, exist_ok=True)
print("[vm] Arsiv acildi:", sorted(p.name for p in work.iterdir()), flush=True)
subprocess.run(["nvidia-smi"], check=True)
"@
        Invoke-ColabPython -Code $UnpackPy -StepName "VM uzerinde arsiv aciliyor ve L4 GPU dogrulaniyor"

        # 6. Gerekli Python paketlerini kur
        Invoke-Checked -FilePath "colab" -Arguments @("install", "-s", $SessionName, "transformers", "peft", "accelerate", "safetensors", "numpy") -StepName "Python bagimliliklari kuruluyor"

        # Qwen3.5 uyumu icin transformers guncelligini kontrol et
        $CheckDepsPy = @"
import subprocess, sys
import transformers, peft, accelerate, safetensors, numpy, torch
print(f"[deps] torch={torch.__version__} transformers={transformers.__version__} peft={peft.__version__}", flush=True)
try:
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained("$BaseModel")
    print(f"[deps] Taban model mimarisi dogrulandi: {cfg.model_type}", flush=True)
except Exception as exc:
    print(f"[deps] transformers guncelleniyor ({exc})...", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers", "peft", "accelerate"], check=True)
    import importlib
    importlib.invalidate_caches()
"@
        Invoke-ColabPython -Code $CheckDepsPy -StepName "Bagimlilik ve Qwen3.5 uyumluluk dogrulamasi"

        # 7. Asama 1: Baz Mapika/decider-2b sifir-atis Turkce olcum
        $Stage1Py = @"
import subprocess, sys
cmd = [
    sys.executable, "$RemoteWork/training/degerlendir.py",
    "--model", "$BaseModel",
    "--val", "$RemoteWork/data/val.jsonl",
    "--test-in", "$RemoteWork/data/test_in.jsonl",
    "--kor", "$RemoteWork/eval/kor_test.jsonl",
    "--simetri", "$RemoteWork/eval/simetri_test.jsonl",
    "--score-mode", "isolated",
    "--out-json", "$RemoteWork/reports/baz_decider2b.json",
]
print("[asama 1]", " ".join(cmd), flush=True)
subprocess.run(cmd, check=True)
"@
        Invoke-ColabPython -Code $Stage1Py -StepName "Asama 1: Baz Mapika/decider-2b sifir-atis Turkce olcum"

        # 8. Asama 2: egit_flash.py L4 bf16 LoRA egitimi + merge
        $Stage2Py = @"
import subprocess, sys
cmd = [
    sys.executable, "$RemoteWork/training/egit_flash.py",
    "--model", "$BaseModel",
    "--train", "$RemoteWork/data/$TrainFileName",
    "--val", "$RemoteWork/data/val.jsonl",
    "--out-dir", "$RemoteWork/outputs/flash_v1",
    "--epochs", "$Epochs",
    "--r", "$Rank",
    "--lora-alpha", "$LoraAlpha",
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
]
print("[asama 2]", " ".join(cmd), flush=True)
subprocess.run(cmd, check=True)
"@
        Invoke-ColabPython -Code $Stage2Py -StepName "Asama 2: egit_flash.py L4 bf16 LoRA egitimi + merge"

        # 9. Asama 3: degerlendir.py --fit-temp kalibrasyon + kor/simetri olcum
        $Stage3Py = @"
import shutil, subprocess, sys
cmd = [
    sys.executable, "$RemoteWork/training/degerlendir.py",
    "--model", "$RemoteWork/outputs/flash_v1/merged_bf16",
    "--val", "$RemoteWork/data/val.jsonl",
    "--test-in", "$RemoteWork/data/test_in.jsonl",
    "--kor", "$RemoteWork/eval/kor_test.jsonl",
    "--simetri", "$RemoteWork/eval/simetri_test.jsonl",
    "--score-mode", "isolated",
    "--fit-temp",
    "--write-config", "$RemoteWork/outputs/flash_v1/decider_config.json",
    "--out-json", "$RemoteWork/reports/flash_v1.json",
]
print("[asama 3]", " ".join(cmd), flush=True)
subprocess.run(cmd, check=True)
shutil.copy2(
    "$RemoteWork/outputs/flash_v1/decider_config.json",
    "$RemoteWork/outputs/flash_v1/merged_bf16/decider_config.json",
)
"@
        Invoke-ColabPython -Code $Stage3Py -StepName "Asama 3: Val sicaklik kalibrasyonu + test_in/kor/simetri olcum"

        # 10. Indirme icin lora_best klasorunu arsivle ve Asama 1-3 ciktilarini GGUF'tan ONCE yerele indir
        $PackOutPy = @"
import pathlib, tarfile
lora_dir = pathlib.Path("$RemoteWork/outputs/flash_v1/lora_best")
out_tar = pathlib.Path("$RemoteWork/outputs/flash_v1/lora_best.tar.gz")
with tarfile.open(out_tar, "w:gz") as tf:
    tf.add(lora_dir, arcname="lora_best")
print(f"[pack] {out_tar} ({out_tar.stat().st_size / (1024*1024):.1f} MB)", flush=True)
"@
        Invoke-ColabPython -Code $PackOutPy -StepName "lora_best cikti arsivi hazirlaniyor"

        New-Item -ItemType Directory -Path $LocalReportsDir -Force | Out-Null
        New-Item -ItemType Directory -Path $LocalArtifactsDir -Force | Out-Null

        Invoke-Checked -FilePath "colab" -Arguments @("download", "-s", $SessionName, "$RemoteWork/reports/baz_decider2b.json", (Join-Path $LocalReportsDir "baz_decider2b.json")) -StepName "Indiriliyor: baz_decider2b.json"
        Invoke-Checked -FilePath "colab" -Arguments @("download", "-s", $SessionName, "$RemoteWork/reports/flash_v1.json", (Join-Path $LocalReportsDir "flash_v1.json")) -StepName "Indiriliyor: flash_v1.json"
        Invoke-Checked -FilePath "colab" -Arguments @("download", "-s", $SessionName, "$RemoteWork/outputs/flash_v1/train_history.json", (Join-Path $LocalArtifactsDir "train_history.json")) -StepName "Indiriliyor: train_history.json"
        Invoke-Checked -FilePath "colab" -Arguments @("download", "-s", $SessionName, "$RemoteWork/outputs/flash_v1/decider_config.json", (Join-Path $LocalArtifactsDir "decider_config.json")) -StepName "Indiriliyor: decider_config.json"

        $LocalLoraTar = Join-Path $LocalArtifactsDir "lora_best.tar.gz"
        Invoke-Checked -FilePath "colab" -Arguments @("download", "-s", $SessionName, "$RemoteWork/outputs/flash_v1/lora_best.tar.gz", $LocalLoraTar) -StepName "Indiriliyor: lora_best.tar.gz"
        if (Get-Command tar -ErrorAction SilentlyContinue) {
            Invoke-Checked -FilePath "tar" -Arguments @("-xzf", $LocalLoraTar, "-C", $LocalArtifactsDir) -StepName "lora_best yerele aciliyor"
        }

        # 11. Asama 4 (Opsiyonel): GGUF donusturme ve parity kontrolu
        if ($ExportGGUF) {
            $Stage4Py = @"
import subprocess, sys
cmd = [
    sys.executable, "$RemoteWork/training/export_gguf.py",
    "--model-dir", "$RemoteWork/outputs/flash_v1/merged_bf16",
    "--out-dir", "$RemoteWork/outputs/gguf",
    "--prefix", "megazeka-decision-flash-v1",
    "--quants", "F16,Q8_0,Q4_K_M",
    "--config", "$RemoteWork/outputs/flash_v1/decider_config.json",
    "--verify-parity",
]
print("[asama 4]", " ".join(cmd), flush=True)
subprocess.run(cmd, check=True)
"@
            Invoke-ColabPython -Code $Stage4Py -StepName "Asama 4: GGUF (F16/Q8_0/Q4_K_M) donusturme ve parity kontrolu"

            New-Item -ItemType Directory -Path $LocalGgufDir -Force | Out-Null
            foreach ($gname in @(
                "parity_report.json",
                "megazeka-decision-flash-v1-Q8_0.gguf",
                "megazeka-decision-flash-v1-Q4_K_M.gguf",
                "megazeka-decision-flash-v1-F16.gguf"
            )) {
                Invoke-Checked -FilePath "colab" -Arguments @("download", "-s", $SessionName, "$RemoteWork/outputs/gguf/$gname", (Join-Path $LocalGgufDir $gname)) -StepName "Indiriliyor: $gname"
            }
        }

        Write-Host "`n==========================================================" -ForegroundColor Green
        Write-Host " TAMAMLANDI! Ciktilar yerele indirildi:" -ForegroundColor Green
        Write-Host "   Raporlar : $LocalReportsDir" -ForegroundColor Green
        Write-Host "   Model    : $LocalArtifactsDir" -ForegroundColor Green
        Write-Host "==========================================================" -ForegroundColor Green
    }
    finally {
        if ($VmCreated) {
            if ($KeepVM) {
                Write-Host "`n[bilgi] -KeepVM secili oldugu icin '$SessionName' oturumu acik birakildi. Kapatmak icin: colab stop -s $SessionName" -ForegroundColor Yellow
            }
            else {
                Write-Host "`n==> Colab L4 VM kapatiliyor (compute unit korumasi): $SessionName" -ForegroundColor Yellow
                & colab stop -s $SessionName
                if ($LASTEXITCODE -ne 0) {
                    Write-Warning "colab stop sifirdan farkli kod dondurdu ($LASTEXITCODE). Kontrol edin: colab sessions"
                }
            }
        }
    }
}
finally {
    if (Test-Path $StageDir) {
        Remove-Item -Recurse -Force $StageDir -ErrorAction SilentlyContinue
    }
    if ($ArchivePath -and (Test-Path $ArchivePath)) {
        Remove-Item -Force $ArchivePath -ErrorAction SilentlyContinue
    }
}
