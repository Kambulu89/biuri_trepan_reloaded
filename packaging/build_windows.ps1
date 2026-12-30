<#
.SYNOPSIS
  Cria dist\BIURI (BIURI.exe) e dist\BIURI-windows.zip, e prova que o executável funciona.
.EXAMPLE
  powershell -ExecutionPolicy Bypass -File packaging\build_windows.ps1
  Usa um ambiente próprio em build\venv. Com -Python indica-se outro Python 3.11/3.12; com -NoVenv usa-se esse Python diretamente.
#>
param([string]$Python = "", [switch]$NoVenv)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

function Invoke-Checked([string]$Exe, [string[]]$Arguments) {
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Falhou (código $LASTEXITCODE): $Exe $($Arguments -join ' ')" }
}

if (-not $Python) {
    if ($NoVenv) { $Python = "python" }
    else { $Python = (& py -3.11 -c "import sys; print(sys.executable)") }
    if (-not $Python) { throw "Python 3.11 não encontrado. Instale-o de https://www.python.org ou indique -Python CAMINHO." }
}
if (-not $NoVenv) {
    $venv = Join-Path $root "build\venv"
    if (-not (Test-Path (Join-Path $venv "Scripts\python.exe"))) { Invoke-Checked $Python @("-m", "venv", $venv) }
    $Python = Join-Path $venv "Scripts\python.exe"
}
Invoke-Checked $Python @("-c", "import sys; assert (3, 11) <= sys.version_info[:2] <= (3, 12) and sys.maxsize > 2**32, 'Use Python 3.11 ou 3.12 de 64 bits'")
Invoke-Checked $Python @("-m", "pip", "install", "--disable-pip-version-check", "-r", "packaging\requirements-build.txt")
Invoke-Checked $Python @("-m", "PyInstaller", "--noconfirm", "--distpath", "dist", "--workpath", "build\pyinstaller", "packaging\biuri.spec")

# O executável treina, guarda, abre, exporta e chama o HermiT; o resultado fica num ficheiro, porque não tem consola.
$report = Join-Path $root "build\smoke.json"
if (Test-Path $report) { Remove-Item $report }
$process = Start-Process -FilePath "dist\BIURI\BIURI.exe" -ArgumentList @("--smoke-test", "`"$report`"") -PassThru
if (-not $process.WaitForExit(1200 * 1000)) { $process.Kill(); throw "O executável não terminou a prova em 20 minutos." }
if (-not (Test-Path $report)) { throw "O executável terminou sem escrever o resultado da prova." }
Get-Content $report -Encoding UTF8
if (-not (Get-Content $report -Raw -Encoding UTF8 | ConvertFrom-Json).ok) { throw "O executável não passou na prova." }

$zip = "dist\BIURI-windows.zip"
if (Test-Path $zip) { Remove-Item $zip }
Compress-Archive -Path "dist\BIURI" -DestinationPath $zip
Write-Host "Pronto: $zip"
