# Runs the whole experiment: subset -> retrieve -> generate (one model at a time) -> report.
# Safe to stop and rerun: finished work is skipped.
param([string]$Config = "config.yaml")
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$py = ".\.venv\Scripts\python.exe"
$ollama = "$env:USERPROFILE\.ollama\models"
# Without this, transformers downloads a second 2.2 GB copy of BGE-M3 in the background.
$env:DISABLE_SAFETENSORS_CONVERSION = "1"

$models = @(
    @{ name = "qwen2-7b";    ollama = "qwen2\7b-instruct-q4_K_M";    port = 8081; extra = @() }
    @{ name = "llama3.1-8b"; ollama = "llama3.1\8b-instruct-q4_K_M"; port = 8082; extra = @() }
    @{ name = "qwen3.5-9b";  ollama = "qwen3.5\9b";                  port = 8083; extra = @("--reasoning", "off") }
)

function Invoke-Stage {
    & $py -u -m @args
    if ($LASTEXITCODE) { throw "'$args' failed" }
}

$out = & $py -c "import sys, yaml; print(yaml.safe_load(open(sys.argv[1], encoding='utf-8'))['out_dir'])" $Config
if (-not (Test-Path "$out\subset_eval.json")) { Invoke-Stage ohr.subset --config $Config }
Invoke-Stage ohr.retrieve --config $Config

foreach ($m in $models) {
    $manifest = Get-Content "$ollama\manifests\registry.ollama.ai\library\$($m.ollama)" -Raw | ConvertFrom-Json
    $digest = ($manifest.layers | Where-Object mediaType -eq "application/vnd.ollama.image.model").digest
    $gguf = "$ollama\blobs\" + $digest.Replace(":", "-")
    $log = "$out\server_$($m.name).log"
    $server = Start-Process .\tools\llama.cpp\llama-server.exe -PassThru -WindowStyle Hidden -RedirectStandardError $log `
        -ArgumentList (@("-m", "`"$gguf`"", "-c", "4096", "-ngl", "99", "--port", $m.port) + $m.extra)
    try {
        $ready = $false
        for ($i = 0; $i -lt 60 -and -not $ready -and -not $server.HasExited; $i++) {
            Start-Sleep 2
            try { $ready = (Invoke-RestMethod "http://127.0.0.1:$($m.port)/health" -TimeoutSec 2).status -eq "ok" } catch {}
        }
        if (-not $ready) { throw "$($m.name) did not start, see $log" }
        Invoke-Stage ohr.generate --config $Config --model $m.name
    } finally {
        if (-not $server.HasExited) { Stop-Process -Id $server.Id -Force; $server.WaitForExit() }
    }
}
Invoke-Stage ohr.report --config $Config
