# pull_results.ps1 — download per-structure results from a GPU instance into
# the local ledger (data/features/md_runs/), then print the checklist.
#   .\aws\pull_results.ps1 -Ip <public-ip>
# Safe to run any time, from multiple instances — results are per-ID files, so
# pulls merge instead of clobbering.
param([Parameter(Mandatory = $true)][string]$Ip)
$ErrorActionPreference = "Stop"
$pem  = "$env:USERPROFILE\.ssh\mlip-md-key.pem"
$base = Split-Path $PSScriptRoot -Parent
$dest = "$base\data\features\md_runs"
if (-not (Test-Path $dest)) { New-Item -ItemType Directory $dest | Out-Null }

scp -i $pem "ubuntu@${Ip}:~/ionic_conductivity/data/features/md_runs/*.json" $dest
Write-Host "pulled into $dest"

$py = Get-Command python -ErrorAction SilentlyContinue
if ($py) { python "$base\aws\md_queue_runner.py" --status }
else { Write-Host "(install python locally to print the checklist: python aws\md_queue_runner.py --status)" }
