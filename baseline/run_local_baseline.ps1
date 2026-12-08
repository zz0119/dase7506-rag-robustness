param([string]$PythonExe)
$ErrorActionPreference = 'Stop'
if (-not $PythonExe) {
    $bundledPython = 'C:\Program Files\WindowsApps\OpenAI.CodexPrimaryRuntime.v26-1203-760-0_26.1203.760.0_x64__3k8sg7r9htsxt\dependencies\python\python.exe'
    if (Test-Path -LiteralPath $bundledPython) { $PythonExe = $bundledPython }
    else { $PythonExe = (Get-Command python -ErrorAction Stop).Source }
}
Push-Location -LiteralPath $PSScriptRoot
try {
    & $PythonExe -m unittest discover -s tests -v
    if ($LASTEXITCODE -ne 0) { throw 'Offline validation failed' }
    & $PythonExe run.py run --split study_dev --input data/model/study_dev_d0.jsonl --gold data/gold/study_dev.jsonl --out results/dev_final
    if ($LASTEXITCODE -ne 0) { throw 'Development run failed' }
    & $PythonExe run.py freeze --dev-run results/dev_final
    if ($LASTEXITCODE -ne 0) { throw 'Configuration freeze failed' }
    & $PythonExe run.py run --split study_test --input data/model/study_test_d0.jsonl --gold data/gold/study_test.jsonl --out results/test_d0
    if ($LASTEXITCODE -ne 0) { throw 'Test run failed' }
    & $PythonExe scripts/finalize.py
    if ($LASTEXITCODE -ne 0) { throw 'Result finalization failed' }
} finally { Pop-Location }
