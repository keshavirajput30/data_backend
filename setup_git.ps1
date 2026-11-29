# DataLens AI - Backend Git Setup and GitHub Push (with Personal Access Token)
# Run: powershell -ExecutionPolicy Bypass -File .\setup_git.ps1

$GIT_NAME  = "Keshavi Rajput"
$GIT_EMAIL = "keshavirajput30@gmail.com"
$GH_USER   = "keshavirajput30"
$REMOTE    = "https://github.com/keshavirajput30/data_backend.git"

# Locate git.exe
$GIT = "C:\Users\kesha_r4p8\AppData\Local\Programs\Git\cmd\git.exe"
if (-not (Test-Path $GIT)) { $GIT = "C:\Program Files\Git\cmd\git.exe" }
if (-not (Test-Path $GIT)) { $GIT = "git" }

Write-Host "Configuring git identity..." -ForegroundColor Cyan
& $GIT config --global user.name  $GIT_NAME
& $GIT config --global user.email $GIT_EMAIL

# Prompt for GitHub Personal Access Token (masked input)
Write-Host ""
Write-Host "Enter your GitHub Personal Access Token (input is hidden):" -ForegroundColor Yellow
$secureToken = Read-Host -AsSecureString
$bstr = [System.Runtime.InteropServices.Marshal]::SecureStringToBSTR($secureToken)
$TOKEN = [System.Runtime.InteropServices.Marshal]::PtrToStringAuto($bstr)
[System.Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr)

if ([string]::IsNullOrWhiteSpace($TOKEN)) {
    Write-Host "ERROR: No token entered. Aborting." -ForegroundColor Red
    exit 1
}

# Save token in Windows Git Credential Manager so future git push/pull works automatically
Write-Host "Saving token to Git Credential Manager..." -ForegroundColor Cyan
$credInput = "protocol=https`nhost=github.com`nusername=$GH_USER`npassword=$TOKEN`n"
$credInput | & $GIT credential approve

if (-not (Test-Path ".git")) {
    Write-Host "Initializing repository..." -ForegroundColor Cyan
    & $GIT init
    & $GIT checkout -b main 2>$null
} else {
    Write-Host "Git repository already initialized." -ForegroundColor Cyan
    & $GIT branch -M main 2>$null
}

Write-Host "Staging all files..." -ForegroundColor Cyan
& $GIT add .

Write-Host "Creating commit..." -ForegroundColor Cyan
& $GIT commit -m "feat: initial DataLens AI backend" 2>&1 | Out-Host

Write-Host "Configuring remote origin..." -ForegroundColor Cyan
& $GIT remote remove origin 2>$null
& $GIT remote add origin $REMOTE

Write-Host "Pushing to GitHub..." -ForegroundColor Cyan
& $GIT push -u origin main

if ($LASTEXITCODE -eq 0) {
    Write-Host ""
    Write-Host "SUCCESS - Backend pushed to: $REMOTE" -ForegroundColor Green
    Write-Host "Next: Connect this repo on https://render.com" -ForegroundColor Cyan
} else {
    Write-Host ""
    Write-Host "Push failed. Check that your token has 'repo' (or Contents: Read & Write) permission." -ForegroundColor Red
}
