$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $ProjectRoot '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $Python)) {
    throw 'Create the .venv Python 3.12 environment first.'
}
& $Python -c 'import sys; assert sys.version_info[:2] == (3, 12), "Python 3.12 is required"'
if ($LASTEXITCODE -ne 0) { throw 'Incorrect Python version.' }
& $Python -m pip install --no-index --find-links (Join-Path $PSScriptRoot 'windows-wheels') 'torch==2.6.0+cu124' 'torchvision==0.21.0+cu124' 'ultralytics==8.3.228'
if ($LASTEXITCODE -ne 0) { throw 'Offline installation failed.' }
& $Python -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Dependency check failed.' }
