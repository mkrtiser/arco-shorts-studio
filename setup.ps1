$ErrorActionPreference = 'Stop'
$ProjectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvPython = Join-Path $ProjectDir '.venv\Scripts\python.exe'

Set-Location -LiteralPath $ProjectDir
if (-not (Test-Path -LiteralPath $VenvPython)) {
    Write-Host 'Creating an isolated Python environment...'
    python -m venv .venv
}

Write-Host 'Installing components (the first run may take a few minutes)...'
& $VenvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw 'Не удалось обновить pip.' }
& $VenvPython -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'Не удалось установить компоненты Arco.' }

& $VenvPython tools/fetch_models.py
if ($LASTEXITCODE -ne 0) {
    Write-Warning 'Some tracking weights are missing. Retry with .venv\Scripts\python.exe tools/fetch_models.py.'
}

if (-not (Test-Path -LiteralPath (Join-Path $ProjectDir 'config.json'))) {
    Copy-Item -LiteralPath (Join-Path $ProjectDir 'config.example.json') -Destination (Join-Path $ProjectDir 'config.json')
}
Set-Content -LiteralPath (Join-Path $ProjectDir '.venv\.shorts_factory_ready') -Value 'ready' -Encoding Ascii
Write-Host 'Setup complete.'
