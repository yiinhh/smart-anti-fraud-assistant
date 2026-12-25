$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $root
$python = Join-Path $root '.venv\bert\Scripts\python.exe'
$logDir = Join-Path $root 'outputs\bert'
New-Item -ItemType Directory -Path $logDir -Force | Out-Null
$log = Join-Path $logDir ('smoke_' + (Get-Date -Format 'yyyyMMdd_HHmmss') + '.log')
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUNBUFFERED = '1'
$deadline = (Get-Date).AddMinutes(90)
$ready = $false
"Waiting for isolated BERT dependencies at $(Get-Date)" | Out-File -LiteralPath $log -Encoding utf8
while ((Get-Date) -lt $deadline) {
    if (Test-Path -LiteralPath $python) {
        # Do not import a partially installed library. Wait for package metadata first.
        $site = Join-Path $root '.venv\bert\Lib\site-packages'
        $installed = foreach ($prefix in @('torch','transformers','accelerate','scikit_learn','pandas')) {
            Test-Path -Path (Join-Path $site ($prefix + '-*.dist-info'))
        }
        if ($installed -notcontains $false) {
            $check = & $python -c "import torch,transformers,accelerate,sklearn,pandas; print(torch.__version__,transformers.__version__); assert torch.cuda.is_available(); print(torch.cuda.get_device_name()); x=torch.randn(64,64,device='cuda'); print((x@x).abs().mean().item())" 2>&1
            $success = ($LASTEXITCODE -eq 0)
            $check | Out-File -LiteralPath $log -Append -Encoding utf8
            if ($success) { $ready = $true; break }
        }
    }
    Start-Sleep -Seconds 20
}
if (-not $ready) { 'FAIL: dependencies or CUDA not ready within 90 minutes' | Tee-Object -FilePath $log -Append; exit 1 }
'Running BERT smoke training' | Tee-Object -FilePath $log -Append
& $python -u scripts/train_bert.py --mode smoke --smoke-train 128 --smoke-eval 64 --batch-size 4 --grad-accum 4 --max-length 256 2>&1 | Tee-Object -FilePath $log -Append
$code = $LASTEXITCODE
"Smoke exit code: $code" | Tee-Object -FilePath $log -Append
exit $code
