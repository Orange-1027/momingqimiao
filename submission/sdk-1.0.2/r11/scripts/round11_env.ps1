# Round-eleven shell environment. ASCII only: Windows PowerShell 5.1 mis-decodes
# non-BOM UTF-8 script files. Dot-source at the start of every pwsh call:
#   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
#   . D:\zhixun-engine\scripts\round11_env.ps1
# The competition workspace directory name contains Unicode curly quotes, so it
# is discovered structurally instead of being typed literally.

$R11WS = (Get-ChildItem -LiteralPath 'D:\Users\1713810750' -Directory -ErrorAction Stop |
    Where-Object { Test-Path (Join-Path $_.FullName 'baseline\cpu-a-guide-20261110-v1') } |
    Select-Object -First 1).FullName
if (-not $R11WS) { throw 'competition workspace not found under D:\Users\1713810750' }

$R11DATA = (Get-ChildItem -LiteralPath $R11WS -Directory -ErrorAction Stop |
    Where-Object { Test-Path (Join-Path $_.FullName 'CMAPSSData') } |
    Select-Object -First 1).FullName
if (-not $R11DATA) { throw 'dataset root not found in competition workspace' }

$R11MAT = (Get-ChildItem -LiteralPath $R11WS -Directory -ErrorAction Stop |
    Where-Object { Test-Path (Join-Path $_.FullName 'SwanLab') } |
    Select-Object -First 1).FullName

$env:ZHIXUN_WORKSPACE = $R11WS
$env:BASELINE_ROOT = Join-Path $R11WS 'baseline'
$env:ZHIXUN_DATA_ROOT = $R11DATA
$env:PYTHONPATH = 'D:\zhixun-engine\src'
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:CUDA_VISIBLE_DEVICES = ''
$PY = 'D:\zhixun-engine\.venv\Scripts\python.exe'
