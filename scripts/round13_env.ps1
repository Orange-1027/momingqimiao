# Round-thirteen shell environment. ASCII only: Windows PowerShell 5.1 mis-decodes
# non-BOM UTF-8 script files. Dot-source at the start of every pwsh call:
#   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
#   . D:\zhixun-engine\scripts\round13_env.ps1
# The competition workspace directory name contains Unicode curly quotes, so it
# is discovered structurally instead of being typed literally.

$R13WS = (Get-ChildItem -LiteralPath 'D:\Users\1713810750' -Directory -ErrorAction Stop |
    Where-Object { Test-Path (Join-Path $_.FullName 'baseline\cpu-a-guide-20261110-v1') } |
    Select-Object -First 1).FullName
if (-not $R13WS) { throw 'competition workspace not found under D:\Users\1713810750' }

$R13DATA = (Get-ChildItem -LiteralPath $R13WS -Directory -ErrorAction Stop |
    Where-Object { Test-Path (Join-Path $_.FullName 'CMAPSSData') } |
    Select-Object -First 1).FullName
if (-not $R13DATA) { throw 'dataset root not found in competition workspace' }

$R13MAT = (Get-ChildItem -LiteralPath $R13WS -Directory -Recurse -Depth 3 -ErrorAction SilentlyContinue |
    Where-Object { $_.Name -eq 'SwanLab' } | Select-Object -First 1)
if ($R13MAT) { $R13MAT = $R13MAT.Parent.FullName } else { $R13MAT = $R13WS }

$env:ZHIXUN_WORKSPACE = $R13WS
$env:BASELINE_ROOT = Join-Path $R13WS 'baseline'
$env:ZHIXUN_DATA_ROOT = $R13DATA
$env:ZHIXUN_REPORT_DIR = $R13MAT
$env:PYTHONPATH = 'D:\zhixun-engine\src'
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:CUDA_VISIBLE_DEVICES = ''
$PY = 'D:\zhixun-engine\.venv\Scripts\python.exe'
$PY01 = 'D:\zhixun-engine\.venv-d01\Scripts\python.exe'
