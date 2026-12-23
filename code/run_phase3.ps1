# Runs one Phase 3 stage. Safe to stop and rerun: finished work is skipped.
#   .\run_phase3.ps1 reliability | generate | verify | results
param([Parameter(Mandatory)][ValidateSet("reliability", "generate", "verify", "results")][string]$Stage)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$py = ".\.venv\Scripts\python.exe"
$ollama = "$env:USERPROFILE\.ollama\models"
$env:DISABLE_SAFETENSORS_CONVERSION = "1"
$env:PYTHONUTF8 = "1"
# Once both models are on disk, do not contact Hugging Face, so that a missing connection cannot hold up a run
$hub = "$env:USERPROFILE\.cache\huggingface\hub"
if ((Test-Path "$hub\models--lytang--MiniCheck-Flan-T5-Large\snapshots\*\pytorch_model.bin") -and (Test-Path "$hub\models--BAAI--bge-m3\snapshots\*")) { $env:HF_HUB_OFFLINE = "1" }

$models = @(
    @{ name = "qwen2-7b";    ollama = "qwen2\7b-instruct-q4_K_M";    port = 8081; extra = @() }
    @{ name = "llama3.1-8b"; ollama = "llama3.1\8b-instruct-q4_K_M"; port = 8082; extra = @() }
    @{ name = "qwen3.5-9b";  ollama = "qwen3.5\9b";                  port = 8083; extra = @("--reasoning", "off") }
)

function Invoke-Py([string]$Exe, [string[]]$Arguments) {
    & $Exe -u -m @Arguments
    if ($LASTEXITCODE) { throw "'$Arguments' failed" }
}

function Invoke-WithServer($Model, [scriptblock]$Work) {
    $manifest = Get-Content "$ollama\manifests\registry.ollama.ai\library\$($Model.ollama)" -Raw | ConvertFrom-Json
    $digest = ($manifest.layers | Where-Object mediaType -eq "application/vnd.ollama.image.model").digest
    $gguf = "$ollama\blobs\" + $digest.Replace(":", "-")
    # --cache-ram 0: the default prompt cache takes up to 8 GB of RAM and is no use here
    $log = "runs\phase3\server_$($Model.name).log"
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
    "reliability" { Invoke-Py $py @("phase3.reliability") }
    "generate" {
        Invoke-Py $py @("phase3.retrieve")
        foreach ($m in $models) {
            Invoke-WithServer $m { Invoke-Py $py @("phase3.answers", "generate", "--model", $m.name) }
        }
    }
    "verify" { Invoke-Py $py @("phase3.answers", "verify") }
    "results" { Invoke-Py $py @("phase3.analyse") }
}
