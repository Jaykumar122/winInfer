param(
    [switch]$Mock = $true,
    [string]$Workspace = 'D:\WinInfer\editor',
    [string]$Bind = '127.0.0.1:8787'
)

$ErrorActionPreference = 'Stop'
$tokenFile = 'D:\WinInfer\editor\.host-token'
$hostExe = 'D:\WinInfer\editor\target\release\wininfer-host.exe'
$ideExe = 'D:\WinInfer\editor\target\release\wininfer-ide.exe'

# Pin wininfer-ide.exe to Power Saving (iGPU) on Windows so GTX 1650 VRAM stays free.
$regPath = 'HKCU:\Software\Microsoft\DirectX\UserGpuPreferences'
if (!(Test-Path $regPath)) {
    New-Item -Path $regPath -Force | Out-Null
}
Set-ItemProperty -Path $regPath -Name $ideExe -Value 'GpuPreference=1;'

$hostArgs = @('--bind', $Bind, '--token-file', $tokenFile)
if ($Mock) {
    $hostArgs += '--mock'
}

Write-Host "Starting wininfer-host ($Bind, mock=$Mock)..."
$hostProc = Start-Process -FilePath $hostExe -ArgumentList $hostArgs -PassThru
Start-Sleep -Milliseconds 600

$env:WININFER_HOST_ADDR = $Bind
if (Test-Path $tokenFile) {
    $env:WININFER_HOST_TOKEN = (Get-Content $tokenFile -Raw).Trim()
}

Write-Host "Starting wininfer-ide on $Workspace..."
try {
    & $ideExe $Workspace
} finally {
    if ($hostProc -and !$hostProc.HasExited) {
        Stop-Process -Id $hostProc.Id -Force
    }
}
