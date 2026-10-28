# Second diarizer on the whole corpus, end to end. Resumable: every step skips
# clips it has already stored, so re-running after an interruption continues.
#     pwsh scripts/run_diarizen_all.ps1
# Logs: logs/diarizen_all/<step>.log. ~9 GPU hours on the 4070 (diarization
# RTF 0.05, ASR 0.03). Batch 16 is the largest that fits 12 GB; 32 pages to RAM.
$ErrorActionPreference = "Stop"
Set-Location (Resolve-Path "$PSScriptRoot\..")
$env:PYTHONUTF8 = "1"
$logs = "logs\diarizen_all"
New-Item -ItemType Directory -Force $logs | Out-Null

function Step($name, $exe, [string[]]$argv) {
    "$(Get-Date -Format s) START $name" | Add-Content "$logs\progress.log"
    & $exe @argv *>> "$logs\$name.log"
    if ($LASTEXITCODE -ne 0) {
        "$(Get-Date -Format s) FAILED $name (exit $LASTEXITCODE)" | Add-Content "$logs\progress.log"
        exit $LASTEXITCODE
    }
    "$(Get-Date -Format s) DONE $name" | Add-Content "$logs\progress.log"
}

Step "1_diarize"   ".venv-diarizen\Scripts\python.exe" @("scripts\run_diarizen.py", "--all", "--batch-size", "16")
Step "2_transcribe" ".venv\Scripts\python.exe" @("scripts\run_inference.py", "--system", "diarizen", "--all")
# --out matters: the default is the baseline's file.
Step "3_score"     ".venv\Scripts\python.exe" @("scripts\score_stage1.py", "--system", "diarizen", "--out", "data\clip_scores_diarizen.parquet")
Step "4_features"  ".venv-ml\Scripts\python.exe" @("scripts\build_features.py", "--system", "diarizen")
Step "5_compare"   ".venv-ml\Scripts\python.exe" @("scripts\run_second_diarizer.py", "--system", "diarizen")
"$(Get-Date -Format s) ALL DONE" | Add-Content "$logs\progress.log"
