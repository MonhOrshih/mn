@echo off
setlocal
set "PAIR_SERVER=%~dp0server.py"
powershell.exe -NoProfile -Command "$ErrorActionPreference='Stop'; $tcp=Get-NetTCPConnection -LocalAddress '127.0.0.1' -LocalPort 8774 -State Listen -ErrorAction SilentlyContinue; if (!$tcp) { Write-Host 'Already stopped.'; exit 0 }; $proc=Get-Process -Id $tcp.OwningProcess; $line=(Get-CimInstance Win32_Process -Filter ('ProcessId='+$proc.Id)).CommandLine; $app=Invoke-RestMethod -Uri 'http://127.0.0.1:8774/health' -TimeoutSec 5; if ($proc.ProcessName -ne 'python' -or $app.app -ne 'mn-local-pairs-v1' -or !$line.Contains($env:PAIR_SERVER)) { throw 'Different server on this port.' }; Stop-Process -InputObject $proc -ErrorAction Stop; Write-Host 'XLM-R and mBERT stopped.'"
if errorlevel 1 pause
