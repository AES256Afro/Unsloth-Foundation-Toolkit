# Unsloth Foundation Toolkit bootstrap — Windows PowerShell
#   irm https://raw.githubusercontent.com/AES256Afro/Unsloth-Foundation-Toolkit/main/scripts/install.ps1 | iex
$ErrorActionPreference = "Stop"

$Repo = "https://github.com/AES256Afro/Unsloth-Foundation-Toolkit"
$Dir  = if ($env:UFT_HOME) { $env:UFT_HOME } else { "$HOME\.uft" }

Write-Host "== Unsloth Foundation Toolkit bootstrap ==" -ForegroundColor Cyan

# 1. Python present?
$py = Get-Command python -ErrorAction SilentlyContinue
if (-not $py) {
    Write-Host "Python not found. Installing Python 3.13 via winget..." -ForegroundColor Yellow
    winget install -e --id Python.Python.3.13 --accept-source-agreements --accept-package-agreements
    $env:Path = [System.Environment]::GetEnvironmentVariable("Path", "Machine") + ";" +
                [System.Environment]::GetEnvironmentVariable("Path", "User")
}

# 2. Get the toolkit
$git = Get-Command git -ErrorAction SilentlyContinue
if ($git) {
    if (Test-Path "$Dir\.git") { git -C $Dir pull --ff-only }
    else { git clone --depth 1 $Repo $Dir }
} else {
    New-Item -ItemType Directory -Force -Path $Dir | Out-Null
    $zip = "$env:TEMP\uft.zip"
    Invoke-WebRequest "$Repo/archive/refs/heads/main.zip" -OutFile $zip
    Expand-Archive $zip -DestinationPath $env:TEMP\uft-extract -Force
    Copy-Item "$env:TEMP\uft-extract\Unsloth-Foundation-Toolkit-main\*" $Dir -Recurse -Force
}

# 3. Install the uft CLI
python -m pip install --user --quiet $Dir

Write-Host ""
Write-Host "Installed. Run:" -ForegroundColor Green
Write-Host "  uft doctor        # diagnose this machine"
Write-Host "  uft install       # get the correct Unsloth install plan"
Write-Host ""

# 4. Instant value: run the doctor now
python -m uft doctor
