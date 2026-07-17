# sync_up.ps1 — copy the code + worklists + CIFs to a GPU instance.
#   .\aws\sync_up.ps1 -Ip <public-ip>
# Also re-uploads any local md_runs/*.json so a fresh instance KNOWS what is
# already done and never recomputes it.
param([Parameter(Mandatory = $true)][string]$Ip)
$ErrorActionPreference = "Stop"
$pem  = "$env:USERPROFILE\.ssh\mlip-md-key.pem"
$base = Split-Path $PSScriptRoot -Parent          # ionic_conductivity/

$payload = @(
    "mlip_md_pilot.py",
    "aws",
    "data/features/md_worklist.csv",
    "data/features/md_pilot20.csv",
    "data/raw/test_cifs/test_randomized_cifs",
    "data/raw/train_cifs/train_randomized_cifs",
    "data/cifs/training",
    "data/raw/cifs"
)
if (Test-Path "$base\data\features\md_runs") { $payload += "data/features/md_runs" }

$tarball = Join-Path $env:TEMP "mlip_payload.tgz"
Push-Location $base
tar -czf $tarball @($payload | Where-Object { Test-Path $_ })
Pop-Location

scp -i $pem -o StrictHostKeyChecking=accept-new $tarball "ubuntu@${Ip}:~/mlip_payload.tgz"
ssh -i $pem "ubuntu@${Ip}" "mkdir -p ~/ionic_conductivity; tar -xzf ~/mlip_payload.tgz -C ~/ionic_conductivity; chmod +x ~/ionic_conductivity/aws/*.sh; echo synced:; ls ~/ionic_conductivity"
Remove-Item $tarball
Write-Host ""
Write-Host "next (on the instance):"
Write-Host "  ssh -i `"$pem`" ubuntu@$Ip"
Write-Host "  bash ~/ionic_conductivity/aws/bootstrap.sh"
Write-Host "  ~/ionic_conductivity/aws/run_all_gpus.sh --limit 20"
