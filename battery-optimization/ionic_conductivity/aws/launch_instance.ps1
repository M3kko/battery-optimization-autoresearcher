# launch_instance.ps1 — launch a g5.12xlarge for MLIP-MD in us-east-2.
#   .\aws\launch_instance.ps1                 # one instance (pilot / full run)
#   .\aws\launch_instance.ps1 -Count 2        # two instances (full run in ~1 day)
param(
    [string]$InstanceType = "g5.12xlarge",
    [int]$Count = 1,
    [int]$DiskGB = 200
)
$ErrorActionPreference = "Stop"
$aws    = "C:\Program Files\Amazon\AWSCLIV2\aws.exe"
$region = "us-east-2"
$key    = "mlip-md-key"
$sg     = "sg-0d2f8bde6b76c361d"

$ami = & $aws ssm get-parameter --region $region `
    --name /aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-22.04/latest/ami-id `
    --query Parameter.Value --output text
Write-Host "AMI: $ami"

$bdm = '[{"DeviceName":"/dev/sda1","Ebs":{"VolumeSize":' + $DiskGB + ',"VolumeType":"gp3","DeleteOnTermination":true}}]'
$bdmFile = Join-Path $env:TEMP "mlip_bdm.json"
Set-Content -Path $bdmFile -Value $bdm -Encoding ascii
$tags = 'ResourceType=instance,Tags=[{Key=Name,Value=mlip-md},{Key=project,Value=battery-optimization}]'

$ids = & $aws ec2 run-instances --region $region `
    --image-id $ami --instance-type $InstanceType --count $Count `
    --key-name $key --security-group-ids $sg `
    --block-device-mappings "file://$bdmFile" `
    --tag-specifications $tags `
    --query "Instances[].InstanceId" --output text
Write-Host "launched: $ids"

& $aws ec2 wait instance-running --region $region --instance-ids $ids.Split()
$info = & $aws ec2 describe-instances --region $region --instance-ids $ids.Split() `
    --query "Reservations[].Instances[].{id:InstanceId,ip:PublicIpAddress}" --output json | ConvertFrom-Json
foreach ($i in $info) {
    Write-Host ""
    Write-Host "instance $($i.id)  public IP $($i.ip)"
    Write-Host "  ssh -i `"$env:USERPROFILE\.ssh\mlip-md-key.pem`" ubuntu@$($i.ip)"
}
Write-Host ""
Write-Host "REMINDER: this instance bills ~`$5.70/hr until terminated:"
Write-Host "  & `"$aws`" ec2 terminate-instances --region $region --instance-ids <id>"
