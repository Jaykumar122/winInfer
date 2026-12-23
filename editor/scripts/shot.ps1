param(
    [Parameter(Mandatory = $true)][string]$Out,
    [string]$Title = "WinInfer",
    [int]$ProcessId = 0
)
# Captures the WinInfer IDE window (by PID or title substring) into a PNG for visual QA.
Add-Type -AssemblyName System.Drawing
Add-Type @"
using System;
using System.Runtime.InteropServices;
public static class WinShot {
    [StructLayout(LayoutKind.Sequential)] public struct RECT { public int L, T, R, B; }
    [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr h, out RECT r);
    [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr h);
    [DllImport("user32.dll")] public static extern bool SetProcessDPIAware();
}
"@
[void][WinShot]::SetProcessDPIAware()
$proc = if ($ProcessId -gt 0) { Get-Process -Id $ProcessId } else {
    Get-Process | Where-Object { $_.MainWindowTitle -like "*$Title*" } | Select-Object -First 1
}
if (-not $proc -or $proc.MainWindowHandle -eq 0) { throw "window not found" }
$h = $proc.MainWindowHandle
[void][WinShot]::SetForegroundWindow($h)
Start-Sleep -Milliseconds 400
$r = New-Object WinShot+RECT
[void][WinShot]::GetWindowRect($h, [ref]$r)
$w = $r.R - $r.L; $hgt = $r.B - $r.T
$bmp = New-Object System.Drawing.Bitmap $w, $hgt
$g = [System.Drawing.Graphics]::FromImage($bmp)
$g.CopyFromScreen($r.L, $r.T, 0, 0, $bmp.Size)
$bmp.Save($Out, [System.Drawing.Imaging.ImageFormat]::Png)
$g.Dispose(); $bmp.Dispose()
"saved $Out ($w x $hgt) at $($r.L),$($r.T)"
