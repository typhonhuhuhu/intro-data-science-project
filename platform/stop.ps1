$ErrorActionPreference='Stop'
$identity=Join-Path $PSScriptRoot 'logs\service.json'
if(!(Test-Path -LiteralPath $identity)){Write-Host '此离线包没有运行记录。';exit 0}
$saved=Get-Content -LiteralPath $identity -Raw | ConvertFrom-Json
$proc=Get-CimInstance Win32_Process -Filter ("ProcessId="+$saved.pid) -ErrorAction SilentlyContinue
if($proc){
  $expected=Join-Path $PSScriptRoot 'offline\launch.py'
  if($proc.CommandLine -notlike ("*"+$expected+"*")){throw '进程与本离线包不一致，未停止。'}
  Stop-Process -Id $saved.pid
}
Remove-Item -LiteralPath $identity
Write-Host '此离线平台已停止。'
