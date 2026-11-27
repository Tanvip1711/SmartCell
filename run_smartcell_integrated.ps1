$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
Write-Host "Installing SmartCell integration dependencies..." -ForegroundColor Cyan
python -m pip install -r requirements-integration.txt
if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed." }
Start-Process "http://127.0.0.1:5000"
python .\integration_app.py
