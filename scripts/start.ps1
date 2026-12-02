$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    throw 'Create the Python environment using the README first.'
}

$tools = Join-Path $env:LOCALAPPDATA 'TextMindTools'
if (-not $env:TEXTMIND_SOFFICE) {
    $writer = Get-ChildItem -Path (Join-Path $tools 'libreoffice-*/portable/program/soffice.exe') -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if ($writer) { $env:TEXTMIND_SOFFICE = $writer.FullName }
}

$started = $null
try {
    try {
        Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/version' -TimeoutSec 2 | Out-Null
    } catch {
        $command = Get-Command ollama -CommandType Application -ErrorAction SilentlyContinue
        $ollama = $command.Source
        if (-not $ollama) {
            $portable = Get-ChildItem -Path (Join-Path $tools 'ollama-*/ollama.exe') -ErrorAction SilentlyContinue |
                Sort-Object LastWriteTime -Descending | Select-Object -First 1
            $ollama = $portable.FullName
        }
        if (-not $ollama) { throw 'Install and configure Ollama using the README first.' }
        $env:OLLAMA_NO_CLOUD = '1'
        $env:OLLAMA_MAX_LOADED_MODELS = '2'
        $started = Start-Process -FilePath $ollama -ArgumentList 'serve' -WindowStyle Hidden -PassThru
    }

    Push-Location $root
    try {
        & $python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --no-access-log
    } finally { Pop-Location }
} finally {
    if ($started -and -not $started.HasExited) { Stop-Process -InputObject $started }
}
