# Runs one Phase 2 stage. Safe to stop and rerun: finished work is skipped.
#   .\run_phase2.ps1 check | pilot | ocr | quality | generate | verify | judge | results
param(
    [Parameter(Mandatory)][ValidateSet("check", "pilot", "ocr", "quality", "generate", "verify", "judge", "results")]
    [string]$Stage,
    [int]$Workers = 4                       # Tesseract processes
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$py = ".\.venv\Scripts\python.exe"
$paddle = ".\.venv-paddle\Scripts\python.exe"
$ollama = "$env:USERPROFILE\.ollama\models"
$env:DISABLE_SAFETENSORS_CONVERSION = "1"
$env:OMP_THREAD_LIMIT = "1"                 # one thread per Tesseract process
$env:PYTHONUTF8 = "1"
# Once both models are on disk, do not contact Hugging Face, so that a missing connection cannot hold up a run
$hub = "$env:USERPROFILE\.cache\huggingface\hub"
if ((Test-Path "$hub\models--lytang--MiniCheck-Flan-T5-Large\snapshots\*\pytorch_model.bin") -and (Test-Path "$hub\models--BAAI--bge-m3\snapshots\*")) { $env:HF_HUB_OFFLINE = "1" }
$env:PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK = "True"

$models = @(
    @{ name = "qwen2-7b";    ollama = "qwen2\7b-instruct-q4_K_M";    port = 8081; extra = @() }
    @{ name = "llama3.1-8b"; ollama = "llama3.1\8b-instruct-q4_K_M"; port = 8082; extra = @() }
    @{ name = "qwen3.5-9b";  ollama = "qwen3.5\9b";                  port = 8083; extra = @("--reasoning", "off") }
)

$vlDir = "tools\PaddleOCR-VL-1.6-GGUF"      # from huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6-GGUF
$vl = @{ name = "paddle_vl"; gguf = "$vlDir\PaddleOCR-VL-1.6-GGUF.gguf"; port = 8084
         extra = @("--mmproj", "$vlDir\PaddleOCR-VL-1.6-GGUF-mmproj.gguf", "-c", "65536", "-kvu", "-np", "16", "--temp", "0") }

function Invoke-Py([string]$Exe, [string[]]$Arguments) {
    & $Exe -u -m @Arguments
    if ($LASTEXITCODE) { throw "'$Arguments' failed" }
}

function Invoke-WithServer($Model, [scriptblock]$Work) {
    $gguf = $Model.gguf
    if (-not $gguf) {
        $manifest = Get-Content "$ollama\manifests\registry.ollama.ai\library\$($Model.ollama)" -Raw | ConvertFrom-Json
        $digest = ($manifest.layers | Where-Object mediaType -eq "application/vnd.ollama.image.model").digest
        $gguf = "$ollama\blobs\" + $digest.Replace(":", "-")
    }
    # --cache-ram 0: the default prompt cache takes up to 8 GB of RAM and is no use here
    $log = "runs\phase2\server_$($Model.name).log"
    $server = Start-Process .\tools\llama.cpp\llama-server.exe -PassThru -WindowStyle Hidden -RedirectStandardError $log `
        -ArgumentList (@("-m", "`"$gguf`"", "-c", "4096", "-ngl", "99", "--cache-ram", "0", "--port", $Model.port) + $Model.extra)
    $server.PriorityClass = "AboveNormal"   # Windows slows hidden programs down; this more than doubled the GPU use
    try {
        $ready = $false
        for ($i = 0; $i -lt 60 -and -not $ready -and -not $server.HasExited; $i++) {
            Start-Sleep 2
            try { $ready = (Invoke-RestMethod "http://127.0.0.1:$($Model.port)/health" -TimeoutSec 2).status -eq "ok" } catch {}
        }
        if (-not $ready) { throw "$($Model.name) did not start, see $log" }
        & $Work
    } finally {
        if (-not $server.HasExited) { Stop-Process -Id $server.Id -Force; $server.WaitForExit() }
    }
}

switch ($Stage) {
    "check" {
        Invoke-Py $py @("phase2.prepare")
        Invoke-Py $py @("phase2.ocr", "check")
    }
    "pilot" {
        Invoke-Py $py @("phase2.ocr", "tesseract", "--limit", "20")
        Invoke-Py $paddle @("phase2.ocr", "ppocr", "--limit", "20")
        Invoke-WithServer $vl { Invoke-Py $paddle @("phase2.ocr", "paddle_vl", "--limit", "20") }
    }
    "ocr" {
        Invoke-Py $py @("phase2.ocr", "tesseract", "--workers", "$Workers")
        Invoke-Py $paddle @("phase2.ocr", "ppocr")
        Invoke-WithServer $vl { Invoke-Py $paddle @("phase2.ocr", "paddle_vl") }
    }
    "quality" { Invoke-Py $py @("phase2.quality") }
    "generate" {
        $c = @("--config", "config_phase2.yaml")
        foreach ($split in "dev", "eval") { Invoke-Py $py (@("ohr.retrieve", "--split", $split) + $c) }
        if (-not (Test-Path "runs\phase2\abstain\questions.jsonl")) { Invoke-Py $py @("phase2.abstain", "retrieve") }
        foreach ($m in $models) {
            Invoke-WithServer $m {
                Invoke-Py $py @("phase2.prepare", "--repro", $m.name)
                foreach ($split in "dev", "eval") { Invoke-Py $py (@("ohr.generate", "--model", $m.name, "--split", $split) + $c) }
                Invoke-Py $py @("phase2.abstain", "generate", "--model", $m.name)
            }
        }
        Invoke-Py $py (@("ohr.report") + $c)
        Invoke-Py $py @("phase2.abstain", "report")
    }
    "verify" {
        Invoke-Py $py @("phase2.verify")
        if (-not (Test-Path "runs\phase2\labels\key.csv")) { Invoke-Py $py @("phase2.labels", "sample"); Invoke-Py $py @("phase2.labels", "extend") }
    }
    "judge" {                               # 10240: some texts it judges do not fit in the usual 4096 tokens
        $judge = $models[2].Clone(); $judge.extra += @("-c", "10240")
        Invoke-WithServer $judge { Invoke-Py $py @("phase2.labels", "judge") }
    }
    "results" {
        Invoke-Py $py @("phase2.labels", "evaluate")
        Invoke-Py $py @("phase2.analyse")
    }
}
