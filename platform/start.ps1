param([int]$Port=8010,[switch]$Check,[switch]$NoBrowser,[switch]$Verify,[switch]$DenyExternalNetwork)
$ErrorActionPreference='Stop'
$bundleRoot=$PSScriptRoot
$python=Join-Path $bundleRoot 'runtime\python\python.exe'
$launch=Join-Path $bundleRoot 'offline\launch.py'
if(!(Test-Path -LiteralPath $python)){throw '内置Python缺失。请完整复制或解压离线包。'}
$checkArgs=@('-I','-S',$launch,'--check')
if($DenyExternalNetwork){$checkArgs+='--deny-external'}
& $python @checkArgs
if($LASTEXITCODE){throw '离线环境检查失败。无需联网安装，请核对离线包完整性。'}
if($Verify){
  & $python -I -S (Join-Path $bundleRoot 'offline\verify_files.py')
  if($LASTEXITCODE){throw '交付文件校验失败。'}
}
if($Check){Write-Host '离线环境检查通过。';exit 0}
$url="http://127.0.0.1:$Port"
$identity=Join-Path $bundleRoot 'logs\service.json'
try{$health=Invoke-RestMethod "$url/api/health" -TimeoutSec 2}catch{$health=$null}
if($health){
  if(!(Test-Path $identity)){throw "端口 $Port 已被其他服务占用，请用 -Port 指定另一端口。"}
  $saved=Get-Content -LiteralPath $identity -Raw | ConvertFrom-Json
  if($saved.root -ne $bundleRoot -or $saved.port -ne $Port){throw '当前端口并非此离线包的运行服务。'}
}else{
  New-Item -ItemType Directory -Path (Join-Path $bundleRoot 'logs') -Force | Out-Null
  $argsList=@('-I','-S',('"'+$launch+'"'),'--port',"$Port")
  if($DenyExternalNetwork){$argsList+='--deny-external'}
  $proc=Start-Process -FilePath $python -ArgumentList $argsList -WorkingDirectory $bundleRoot -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $bundleRoot 'logs\server.log') -RedirectStandardError (Join-Path $bundleRoot 'logs\server-error.log')
  @{pid=$proc.Id;root=$bundleRoot;port=$Port;created=(Get-Date).ToString('o')} | ConvertTo-Json | Set-Content -LiteralPath $identity -Encoding UTF8
  $ready=$false
  for($attempt=0;$attempt -lt 40;$attempt++){
    Start-Sleep -Milliseconds 500
    if($proc.HasExited){throw '启动失败。请查看logs/server-error.log。'}
    try{$health=Invoke-RestMethod "$url/api/health" -TimeoutSec 2;if($health.status -eq 'ok'){$ready=$true;break}}catch{}
  }
  if(!$ready){throw '启动超时。请查看logs/server-error.log。'}
}
Write-Host "离线平台已运行 $url/overview" -ForegroundColor Cyan
Write-Host "情景预测 $url/predict"
Write-Host '无需Node.js、系统Python、网络或地图密钥。使用stop.ps1关闭本包服务。'
if(!$NoBrowser){Start-Process "$url/overview"}
